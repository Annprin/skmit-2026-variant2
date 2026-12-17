// Variant 2: fictitious domains, five-point differences, Jacobi PCG.
#pragma once
#include "profile.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>
#ifdef __linux__
#include <sched.h>
#include <unistd.h>
#endif
#ifdef USE_MPI
#define OMPI_SKIP_MPICXX 1
#include <mpi.h>
#endif
#ifdef _OPENMP
#include <omp.h>
#endif

struct Point { double x, y; };

// Sutherland-Hodgman clipping by the three exact half-planes of the triangle.
// D = { y >= 0, x+y >= 0, x+2*y <= 1 }.
#ifdef __CUDACC__
__host__ __device__
#endif
inline double cell_area(double x, double y, double hx, double hy, bool *clipped=NULL) {
    if (clipped) *clipped=false;
    const double rx=hx*0.5, ry=hy*0.5;
    // Extrema of all three affine inequalities on a rectangular cell.
    if (y>=ry && x+y>=rx+ry && 1-x-2*y>=rx+2*ry) return hx*hy;
    // Separating axes of the triangle and rectangle. Equality has zero area.
    if (y+ry<=0 || y-ry>=1 || x+rx<=-1 || x-rx>=1 ||
        x+y+rx+ry<=0 || 1-x-2*y+rx+2*ry<=0) return 0;
    if (clipped) *clipped=true;
    // Only boundary cells reach clipping. A rectangle clipped by a triangle
    // has at most seven distinct vertices; no heap allocation is needed.
    Point p[8]={{x-rx,y-ry},{x+rx,y-ry},{x+rx,y+ry},{x-rx,y+ry}}, q[8];
    int count=4;
    const double a[3] = {0, 1, -1}, b[3] = {1, 1, -2}, c[3] = {0, 0, 1};
    for (int k=0; k<3 && count; ++k) {
        int next=0;
        for (int i=0; i<count; ++i) {
            Point s=p[i], t=p[(i+1)%count];
            double ds=a[k]*s.x+b[k]*s.y+c[k], dt=a[k]*t.x+b[k]*t.y+c[k];
            if (ds>=0) q[next++]=s;
            // Strict sign changes avoid duplicated vertices at an endpoint.
            if ((ds>0 && dt<0) || (ds<0 && dt>0)) {
                double v=ds/(ds-dt);
                q[next++]=Point{s.x+v*(t.x-s.x), s.y+v*(t.y-s.y)};
            }
        }
        count=next;
        for (int i=0;i<count;++i) p[i]=q[i];
    }
    // Translate to the cell centre before the shoelace sum: avoid cancellation.
    double area=0;
    for (int i=0; i<count; ++i) {
        Point s=p[i], t=p[(i+1)%count];
        area+=(s.x-x)*(t.y-y)-(s.y-y)*(t.x-x);
    }
    const double v=(area<0 ? -area : area)*0.5;
    return v<hx*hy ? v : hx*hy;
}

struct Options {
    int m=80, n=80, repeats=5, max_iter=0, warmups=1;
    double tol=1e-8;
    bool manufactured=false;
    std::string solution, result, history, placement, kernel="persistent";
};

Options parse(int argc, char **argv) {
    Options o;
    for (int i=1; i<argc; ++i) {
        std::string key=argv[i];
        if (key=="--manufactured") { o.manufactured=true; continue; }
        if (key=="--help") {
            std::cout << "--m M --n N --tol DELTA --repeats R --warmups W --max-iter K\n"
                         "--solution FILE.csv --result FILE.json --history FILE.csv\n"
                         "--kernel persistent|forkjoin --placement PREFIX\n"
                         "--manufactured: validation problem with exact sin(x+y)\n";
            std::exit(0);
        }
        if (++i==argc) throw std::runtime_error("Missing option value: "+key);
        std::string value=argv[i];
        size_t used=0;
        if (key=="--m" || key=="--n" || key=="--repeats" || key=="--max-iter" || key=="--warmups") {
            int v=std::stoi(value, &used);
            if (used!=value.size()) throw std::runtime_error("Invalid integer");
            if (key=="--m") o.m=v;
            if (key=="--n") o.n=v;
            if (key=="--repeats") o.repeats=v;
            if (key=="--max-iter") o.max_iter=v;
            if (key=="--warmups") o.warmups=v;
        } else if (key=="--tol") {
            o.tol=std::stod(value, &used);
            if (used!=value.size()) throw std::runtime_error("Invalid tolerance");
        } else if (key=="--solution") o.solution=value;
        else if (key=="--result") o.result=value;
        else if (key=="--history") o.history=value;
        else if (key=="--placement") o.placement=value;
        else if (key=="--kernel") o.kernel=value;
        else throw std::runtime_error("Unknown option: "+key);
    }
    if (o.m<3 || o.n<3 || o.repeats<1 || o.max_iter<0 || o.warmups<0 ||
        !std::isfinite(o.tol) || o.tol<=0)
        throw std::runtime_error("Require M,N >= 3, repeats >= 1, tolerance > 0");
    if (o.kernel!="persistent" && o.kernel!="forkjoin")
        throw std::runtime_error("Kernel must be persistent or forkjoin");
    if (static_cast<long long>(o.m-1)*(o.n-1)>std::numeric_limits<int>::max())
        throw std::runtime_error("Grid is too large for MPI counts");
    return o;
}

// Split grid intervals. Geometric subdomains include their shared endpoints;
// interface unknowns have a unique owner. Counts differ by at most one.
struct Domain {
    int rank=0, size=1, px=1, py=1, cx=0, cy=0, i0=1, j0=1, nx=0, ny=0;
#ifdef USE_MPI
    MPI_Comm comm=MPI_COMM_NULL;
    int left=MPI_PROC_NULL, right=MPI_PROC_NULL, down=MPI_PROC_NULL, up=MPI_PROC_NULL;
#endif
    std::vector<double> send_down, send_up, recv_down, recv_up;
    Domain(int m, int n) {
#ifdef USE_MPI
        MPI_Comm_size(MPI_COMM_WORLD, &size);
        double best=std::numeric_limits<double>::infinity();
        for (int x=1; x<=size; ++x) if (size%x==0) {
            int y=size/x;
            if (x>=m || y>=n) continue;
            double xmin=m/x+1, xmax=(m+x-1)/x+1;
            double ymin=n/y+1, ymax=(n+y-1)/y+1;
            if (xmin/ymax<0.5 || xmax/ymin>2.0) continue;
            double score=std::abs(std::log((double(m)/x)/(double(n)/y)));
            if (score<best) { best=score; px=x; py=y; }
        }
        if (!std::isfinite(best)) throw std::runtime_error("No domain partition meets aspect ratio [1/2,2]");
        int dims[2]={px,py}, periods[2]={0,0}, coords[2];
        MPI_Cart_create(MPI_COMM_WORLD, 2, dims, periods, 0, &comm);
        MPI_Comm_rank(comm,&rank);
        MPI_Cart_coords(comm,rank,2,coords);
        cx=coords[0]; cy=coords[1];
        MPI_Cart_shift(comm,0,1,&left,&right);
        MPI_Cart_shift(comm,1,1,&down,&up);
#endif
        int xb=cx*(m/px)+std::min(cx,m%px), xe=xb+m/px+(cx<m%px);
        int yb=cy*(n/py)+std::min(cy,n%py), ye=yb+n/py+(cy<n%py);
        i0=std::max(1,xb); j0=std::max(1,yb);
        nx=xe-i0; ny=ye-j0;
        send_down.resize(nx); send_up.resize(nx); recv_down.resize(nx); recv_up.resize(nx);
    }
    size_t at(int i,int j) const { return size_t(i)*(ny+2)+j; }
    size_t storage() const { return size_t(nx+2)*(ny+2); }
    void sum(double *v,int count) const {
#ifdef USE_MPI
        TIMER(GLOBAL);
        MPI_Allreduce(MPI_IN_PLACE,v,count,MPI_DOUBLE,MPI_SUM,comm);
#else
        (void)v; (void)count;
#endif
    }
    double maximum(double v) const {
#ifdef USE_MPI
        TIMER(GLOBAL);
        MPI_Allreduce(MPI_IN_PLACE,&v,1,MPI_DOUBLE,MPI_MAX,comm);
#endif
        return v;
    }
    void barrier() const {
#ifdef USE_MPI
        MPI_Barrier(comm);
#endif
    }
    void exchange(std::vector<double> &v) {
#ifdef USE_MPI
        if (size==1) return;
        TIMER(HALO);
        MPI_Sendrecv(&v[at(1,1)],ny,MPI_DOUBLE,left,10,
                     &v[at(nx+1,1)],ny,MPI_DOUBLE,right,10,comm,MPI_STATUS_IGNORE);
        MPI_Sendrecv(&v[at(nx,1)],ny,MPI_DOUBLE,right,11,
                     &v[at(0,1)],ny,MPI_DOUBLE,left,11,comm,MPI_STATUS_IGNORE);
        PHASE(PACK);
        for (int i=1;i<=nx;++i) {
            send_down[i-1]=v[at(i,1)]; send_up[i-1]=v[at(i,ny)];
        }
        PHASE(HALO);
        MPI_Sendrecv(send_down.data(),nx,MPI_DOUBLE,down,20,
                     recv_up.data(),nx,MPI_DOUBLE,up,20,comm,MPI_STATUS_IGNORE);
        MPI_Sendrecv(send_up.data(),nx,MPI_DOUBLE,up,21,
                     recv_down.data(),nx,MPI_DOUBLE,down,21,comm,MPI_STATUS_IGNORE);
        PHASE(PACK);
        for (int i=1;i<=nx;++i) {
            if (down!=MPI_PROC_NULL) v[at(i,0)]=recv_down[i-1];
            if (up!=MPI_PROC_NULL) v[at(i,ny+1)]=recv_up[i-1];
        }
#else
        (void)v;
#endif
    }
};

struct Stats {
    int iterations=0,restarts=0,threads=1;
    bool converged=false;
    double seconds=0,update=0,residual=0,relative=0,energy=0,exact_error=0,checksum=0;
};

template<class Grid>
void write_solution(const std::string &path,Grid &a,const std::vector<double> &u) {
    if (path.empty()) return;
    Domain &d=a.d;
    std::vector<double> local;
    for (int i=1;i<=d.nx;++i) for (int j=1;j<=d.ny;++j) local.push_back(u[d.at(i,j)]);
    int meta[4]={d.i0,d.j0,d.nx,d.ny};
    std::vector<int> metadata(4*d.size),counts(d.size),offsets(d.size);
    std::vector<double> all;
#ifdef USE_MPI
    MPI_Gather(meta,4,MPI_INT,metadata.data(),4,MPI_INT,0,d.comm);
#else
    std::copy(meta,meta+4,metadata.begin());
#endif
    if (d.rank==0) {
        for (int k=0;k<d.size;++k) {
            counts[k]=metadata[4*k+2]*metadata[4*k+3];
            if (k>0) offsets[k]=offsets[k-1]+counts[k-1];
        }
        all.resize((a.o.m-1)*(a.o.n-1));
    }
#ifdef USE_MPI
    MPI_Gatherv(local.data(),int(local.size()),MPI_DOUBLE,all.data(),counts.data(),offsets.data(),MPI_DOUBLE,0,d.comm);
#else
    all=local;
#endif
    if (d.rank!=0) return;
    std::vector<double> grid(size_t(a.o.m+1)*(a.o.n+1),0);
    for (int k=0;k<d.size;++k) {
        int z=offsets[k];
        for (int i=0;i<metadata[4*k+2];++i) for (int j=0;j<metadata[4*k+3];++j)
            grid[size_t(metadata[4*k]+i)*(a.o.n+1)+metadata[4*k+1]+j]=all[z++];
    }
    std::ofstream out(path.c_str());
    if (!out) throw std::runtime_error("Cannot write solution: "+path);
    out<<std::setprecision(17)<<"i,j,x,y,w,inside\n";
    for (int i=0;i<=a.o.m;++i) for (int j=0;j<=a.o.n;++j) {
        double x=a.ax+i*a.hx,y=a.ay+j*a.hy;
        bool inside=y>=-1e-14 && x+y>=-1e-14 && x+2*y<=1+1e-14;
        out<<i<<','<<j<<','<<x<<','<<y<<','<<grid[size_t(i)*(a.o.n+1)+j]+std::sin(x+y)<<','<<inside<<'\n';
    }
}

