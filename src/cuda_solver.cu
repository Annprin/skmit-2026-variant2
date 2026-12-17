// MPI + CUDA Jacobi PCG. Only warp register shuffles and global memory.
#include <cuda_runtime.h>
#include "problem.hpp"

static void check_cuda(cudaError_t status,const char *op) {
    if (status!=cudaSuccess) throw std::runtime_error(std::string(op)+": "+cudaGetErrorString(status));
}
#define CUDA(op) check_cuda((op),#op)
static void wait_gpu() { CUDA(cudaGetLastError()); CUDA(cudaDeviceSynchronize()); }

struct Mesh {
    int nx,ny,i0,j0,stride,length;
    double hx,hy,ix,iy,penalty,lap;
    double *diag,*inv,*rhs,*u,*p,*ap,*r,*z;
    __device__ bool inside(int k) const {
        return k>=stride && k<length-stride && (k%stride)>0 && (k%stride)<=ny;
    }
    __device__ double apply(const double *v,int k) const {
        return diag[k]*v[k]-ix*(v[k-stride]+v[k+stride])-iy*(v[k-1]+v[k+1]);
    }
};
struct Values { double a,b,c,d,peak; };
const int BLOCK=256;
#define EACH(k,count) for (int k=blockIdx.x*blockDim.x+threadIdx.x;k<(count);k+=blockDim.x*gridDim.x)

// The inactive elements of the last warp contribute zero. All 32 lanes vote.
template<int N> __device__ void emit(Values v,Values *out) {
    for (int offset=16;offset;offset>>=1) {
        v.a+=__shfl_down_sync(0xffffffffu,v.a,offset);
        if (N>=2) v.b+=__shfl_down_sync(0xffffffffu,v.b,offset);
        if (N>=3) v.c+=__shfl_down_sync(0xffffffffu,v.c,offset);
        if (N>=4) v.d+=__shfl_down_sync(0xffffffffu,v.d,offset);
        if (N==5) v.peak=fmax(v.peak,__shfl_down_sync(0xffffffffu,v.peak,offset));
    }
    if ((threadIdx.x&31)==0) out[(blockIdx.x*blockDim.x+threadIdx.x)/32]=v;
}
template<int N> __global__ void finish_sums(const Values *in,int count,Values *out) {
    Values v={};
    EACH(k,count) {
        v.a+=in[k].a;
        if (N>=2) v.b+=in[k].b;
        if (N>=3) v.c+=in[k].c;
        if (N>=4) v.d+=in[k].d;
        if (N==5) v.peak=fmax(v.peak,in[k].peak);
    }
    emit<N>(v,out);
}

__global__ void coefficients(Mesh g,bool manufactured) {
    EACH(k,g.length) {
        g.u[k]=0; g.p[k]=0;
        if (!g.inside(k)) continue;
        int i=k/g.stride, j=k%g.stride;
        double x=-1.25+(g.i0+i-1)*g.hx, y=-0.25+(g.j0+j-1)*g.hy;
        double fraction=cell_area(x,y,g.hx,g.hy)/(g.hx*g.hy);
        double value=sin(x+y);
        g.diag[k]=2*g.ix+2*g.iy+(1-fraction)/g.penalty;
        g.inv[k]=1/g.diag[k];
        g.rhs[k]=(manufactured ? 2*value : fraction)+g.lap*value;
    }
}
template<bool restart> __global__ void initial(Mesh g,Values *partial) {
    Values v={};
    EACH(k,g.length) if (g.inside(k)) {
        double r=g.rhs[k]-(restart ? g.apply(g.u,k) : 0.0);
        double z=g.inv[k]*r;
        g.r[k]=r; g.z[k]=z; g.p[k]=z;
        v.a+=r*z; v.b+=r*r;
    }
    emit<2>(v,partial);
}
__global__ void apply_dots(Mesh g,Values *partial) {
    Values v={};
    EACH(k,g.length) if (g.inside(k)) {
        double p=g.p[k], ap=g.apply(g.p,k);
        g.ap[k]=ap;
        v.a+=p*ap; v.b+=p*p;
    }
    emit<2>(v,partial);
}
__global__ void step(Mesh g,double alpha,Values *partial) {
    Values v={};
    EACH(k,g.length) if (g.inside(k)) {
        double u=g.u[k]+alpha*g.p[k], r=g.r[k]-alpha*g.ap[k], z=g.inv[k]*r;
        g.u[k]=u; g.r[k]=r; g.z[k]=z;
        v.a+=r*z; v.b+=r*r; v.c-=0.5*(g.rhs[k]+r)*u;
    }
    emit<3>(v,partial);
}
__global__ void direction(Mesh g,double beta) {
    EACH(k,g.length) if (g.inside(k)) g.p[k]=g.z[k]+beta*g.p[k];
}
__global__ void undo(Mesh g,double alpha) {
    EACH(k,g.length) if (g.inside(k)) g.u[k]-=alpha*g.p[k];
}
__global__ void verify_stencil(Mesh g) {
    EACH(k,g.length) if (g.inside(k)) g.ap[k]=g.apply(g.u,k);
}
__global__ void verify_solution(Mesh g,Values *partial) {
    Values v={};
    EACH(k,g.length) if (g.inside(k)) {
        double b=g.rhs[k],u=g.u[k],au=g.ap[k],r=b-au;
        v.a+=r*r; v.b+=b*b; v.c+=0.5*u*au-b*u; v.d+=u;
        v.peak=fmax(v.peak,fabs(u));
    }
    emit<5>(v,partial);
}
template<bool unpack> __global__ void edge(double *x,double *buffer,int first,int stride,int n) {
    EACH(k,n) {
        if (unpack) x[first+k*stride]=buffer[k];
        else buffer[k]=x[first+k*stride];
    }
}

struct Gpu {
    Domain &d;
    Mesh g;
    int blocks;
    Values *partial,*temp;
    double *vectors,*buffer,*send,*recv;
    Gpu(const Options &o,Domain &domain):d(domain),g() {
        MPI_Comm local;
        MPI_Comm_split_type(d.comm,MPI_COMM_TYPE_SHARED,d.rank,MPI_INFO_NULL,&local);
        int index,count,available;
        MPI_Comm_rank(local,&index); MPI_Comm_size(local,&count);
        MPI_Comm_free(&local);
        CUDA(cudaGetDeviceCount(&available));
        if (count>available) throw std::runtime_error("Need one visible GPU per local MPI rank");
        CUDA(cudaSetDevice(index));
        cudaDeviceProp info; CUDA(cudaGetDeviceProperties(&info,index));
        char bus[32]; CUDA(cudaDeviceGetPCIBusId(bus,sizeof(bus),index));
        profile.device=info.name; profile.bus=bus;
        const double hx=2.5/o.m,hy=1.5/o.n,h=std::max(hx,hy);
        g.nx=d.nx; g.ny=d.ny; g.i0=d.i0; g.j0=d.j0; g.stride=d.ny+2;
        if (d.storage()>size_t(std::numeric_limits<int>::max()-4096*BLOCK))
            throw std::runtime_error("Padded mesh exceeds device index range");
        g.length=int(d.storage()); g.hx=hx; g.hy=hy;
        g.ix=1/(hx*hx); g.iy=1/(hy*hy); g.penalty=(h*h)*(h*h);
        g.lap=-4*(std::pow(std::sin(hx/2),2)*g.ix+std::pow(std::sin(hy/2),2)*g.iy);
        blocks=std::min(4096,1+(g.length-1)/BLOCK);
        size_t bytes=d.storage()*8*sizeof(double);
        size_t scratch=(blocks*BLOCK/32+32)*sizeof(Values);
        size_t edge_bytes=std::max(g.nx,g.ny)*sizeof(double);
        size_t free_bytes,total; CUDA(cudaMemGetInfo(&free_bytes,&total));
        profile.capacity=total; profile.memory=bytes+scratch+edge_bytes;
        if (profile.memory>free_bytes) throw std::runtime_error("Insufficient free GPU memory");
        CUDA(cudaMalloc(&vectors,bytes));
        g.diag=vectors; g.inv=g.diag+g.length; g.rhs=g.inv+g.length;
        g.u=g.rhs+g.length; g.p=g.u+g.length; g.ap=g.p+g.length;
        g.r=g.ap+g.length; g.z=g.r+g.length;
        CUDA(cudaMalloc(&partial,scratch)); temp=partial+blocks*BLOCK/32;
        CUDA(cudaMalloc(&buffer,edge_bytes));
        CUDA(cudaMallocHost(&send,edge_bytes)); CUDA(cudaMallocHost(&recv,edge_bytes));
        PHASE(COEFF);
        coefficients<<<blocks,BLOCK>>>(g,o.manufactured); wait_gpu();
        PHASE(INIT);
    }
    void release() {
        CUDA(cudaFreeHost(send)); CUDA(cudaFreeHost(recv)); CUDA(cudaFree(buffer));
        CUDA(cudaFree(partial)); CUDA(cudaFree(vectors)); CUDA(cudaDeviceReset());
    }
    template<int N> Values sums() {
        Phase caller=profile.phase;
        PHASE(REDUCE);
        finish_sums<N><<<4,BLOCK>>>(partial,blocks*BLOCK/32,temp);
        finish_sums<N><<<1,32>>>(temp,32,partial);
        wait_gpu();
        PHASE(D2H);
        Values local;
        CUDA(cudaMemcpy(&local,partial,sizeof(local),cudaMemcpyDeviceToHost));
        PHASE(caller);
        double v[4]={local.a,local.b,local.c,local.d};
        if (d.size>1) d.sum(v,N==5 ? 4 : N);
        if (N==5 && d.size>1) local.peak=d.maximum(local.peak);
        return Values{v[0],v[1],v[2],v[3],local.peak};
    }
    void transfer(double *x,int neighbor,int start,int ghost,int stride,int n,int tag) {
        if (neighbor==MPI_PROC_NULL) return;
        int nb=(n+BLOCK-1)/BLOCK;
        if (stride!=1) {
            PHASE(PACK); edge<false><<<nb,BLOCK>>>(x,buffer,start,stride,n); wait_gpu();
        }
        PHASE(D2H);
        CUDA(cudaMemcpy(send,stride==1 ? x+start : buffer,n*sizeof(double),cudaMemcpyDeviceToHost));
        PHASE(HALO);
        MPI_Sendrecv(send,n,MPI_DOUBLE,neighbor,tag,recv,n,MPI_DOUBLE,neighbor,tag,d.comm,MPI_STATUS_IGNORE);
        PHASE(H2D);
        CUDA(cudaMemcpy(stride==1 ? x+ghost : buffer,recv,n*sizeof(double),cudaMemcpyHostToDevice));
        CUDA(cudaDeviceSynchronize());
        if (stride!=1) {
            PHASE(PACK); edge<true><<<nb,BLOCK>>>(x,buffer,ghost,stride,n); wait_gpu();
        }
    }
    void exchange(double *x) {
        if (d.size==1) return;
        transfer(x,d.left,d.at(1,1),d.at(0,1),1,d.ny,10);
        transfer(x,d.right,d.at(d.nx,1),d.at(d.nx+1,1),1,d.ny,10);
        transfer(x,d.down,d.at(1,1),d.at(1,0),g.stride,d.nx,20);
        transfer(x,d.up,d.at(1,d.ny),d.at(1,d.ny+1),g.stride,d.nx,20);
    }
};

struct OutputGrid { Domain &d; Options o; double ax,ay,hx,hy; };
void run_cuda(const Options &o,Domain &d,Stats &s) {
    Gpu gpu(o,d);
    Mesh g=gpu.g;
    const int blocks=gpu.blocks;
    const double weight=g.hx*g.hy;
    const int unknowns=(o.m-1)*(o.n-1);
    const int limit=o.max_iter ? std::min(o.max_iter,unknowns) : unknowns;
    d.barrier();
    PHASE(START);
    const double before=profile.elapsed();
    initial<false><<<blocks,BLOCK>>>(g,gpu.partial); wait_gpu();
    double rho=gpu.sums<2>().a,previous=0;
    s.converged=rho==0;
    for (int it=1;it<=limit && !s.converged;++it) {
        gpu.exchange(g.p);
        PHASE(APPLY);
        apply_dots<<<blocks,BLOCK>>>(g,gpu.partial); wait_gpu();
        Values prod=gpu.sums<2>();
        if (!(prod.a>0) || !std::isfinite(prod.a)) throw std::runtime_error("Invalid PCG denominator");
        const double alpha=rho/prod.a;
        PHASE(UPDATE);
        step<<<blocks,BLOCK>>>(g,alpha,gpu.partial); wait_gpu();
        Values next=gpu.sums<3>();
        s.iterations=it;
        s.update=std::abs(alpha)*std::sqrt(weight*prod.b);
        const double energy=weight*next.c;
        if (!std::isfinite(energy) || !std::isfinite(next.a)) throw std::runtime_error("Nonfinite PCG state");
        if (energy>previous+512*std::numeric_limits<double>::epsilon()*std::max(1.0,std::abs(previous))) {
            if (++s.restarts>8) throw std::runtime_error("Repeated PCG functional increases");
            PHASE(RESTART);
            undo<<<blocks,BLOCK>>>(g,alpha); wait_gpu();
            gpu.exchange(g.u);
            PHASE(RESTART);
            initial<true><<<blocks,BLOCK>>>(g,gpu.partial); wait_gpu();
            rho=gpu.sums<2>().a;
            continue;
        }
        previous=energy;
        if (s.update<o.tol || next.a==0) { s.converged=true; break; }
        PHASE(DIR);
        direction<<<blocks,BLOCK>>>(g,next.a/rho); wait_gpu();
        rho=next.a;
    }
    PHASE(CHECK_APPLY);
    profile.pcg=profile.elapsed()-before;
    gpu.exchange(g.u);
    PHASE(CHECK_APPLY);
    verify_stencil<<<blocks,BLOCK>>>(g); wait_gpu();
    PHASE(CHECK);
    verify_solution<<<blocks,BLOCK>>>(g,gpu.partial); wait_gpu();
    Values v=gpu.sums<5>();
    s.relative=std::sqrt(v.a/std::max(v.b,std::numeric_limits<double>::min()));
    s.energy=v.c*weight; s.checksum=v.d*weight; s.exact_error=v.peak;
    PHASE(FINISH);
    std::vector<double> u(d.storage());
    PHASE(D2H);
    CUDA(cudaMemcpy(u.data(),g.u,d.storage()*sizeof(double),cudaMemcpyDeviceToHost));
    PHASE(FINISH);
    OutputGrid grid={d,o,-1.25,-0.25,g.hx,g.hy};
    write_solution(o.solution,grid,u);
    gpu.release();
}
#include "profile_main.hpp"
