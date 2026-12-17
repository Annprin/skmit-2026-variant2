// Variant 2: fictitious domains, five-point differences, Jacobi PCG.
// One implementation, four independently built executables (see Makefile).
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

struct Point { double x, y; };

// Sutherland-Hodgman clipping by the three exact half-planes of the triangle.
// D = { y >= 0, x+y >= 0, x+2*y <= 1 }.
double cell_area(double x, double y, double hx, double hy, bool *clipped=NULL) {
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
        std::copy(q,q+count,p);
    }
    // Translate to the cell centre before the shoelace sum: avoid cancellation.
    double area=0;
    for (int i=0; i<count; ++i) {
        Point s=p[i], t=p[(i+1)%count];
        area+=(s.x-x)*(t.y-y)-(s.y-y)*(t.x-x);
    }
    return std::max(0.0, std::min(hx*hy, std::abs(area)*0.5));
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
    std::vector<double> send_down, send_up, recv_down, recv_up;
    Domain(int m, int n) {
        int xb=cx*(m/px)+std::min(cx,m%px), xe=xb+m/px+(cx<m%px);
        int yb=cy*(n/py)+std::min(cy,n%py), ye=yb+n/py+(cy<n%py);
        i0=std::max(1,xb); j0=std::max(1,yb);
        nx=xe-i0; ny=ye-j0;
        send_down.resize(nx); send_up.resize(nx); recv_down.resize(nx); recv_up.resize(nx);
    }
    size_t at(int i,int j) const { return size_t(i)*(ny+2)+j; }
    size_t storage() const { return size_t(nx+2)*(ny+2); }
    void sum(double *v,int count) const {
        (void)v; (void)count;
    }
    double maximum(double v) const {
        return v;
    }
    void barrier() const {
    }
    void exchange(std::vector<double> &v) {
        (void)v;
    }
};

struct Problem {
    Options o;
    Domain &d;
    // A padded enclosing rectangle: closure(D) is strictly inside Pi.
    const double ax=-1.25, bx=1.25, ay=-0.25, by=1.25;
    double hx,hy,weight,epsilon,ix,iy,area=0;
    long long inside_cells=0,outside_cells=0,clipped_cells=0;
    std::vector<double> diag,inv_diag,rhs;
    Problem(const Options &options,Domain &domain):o(options),d(domain),
        hx((bx-ax)/o.m),hy((by-ay)/o.n),weight(hx*hy),
        epsilon(std::pow(std::max(hx,hy),2)),ix(1/(hx*hx)),iy(1/(hy*hy)),
        diag(d.storage(),0),inv_diag(d.storage(),0),rhs(d.storage(),0) {
        double local_area=0;
        long long inside=0,outside=0,clipped_count=0;
        const double lap_factor=-4*(std::pow(std::sin(hx/2),2)*ix+std::pow(std::sin(hy/2),2)*iy);
        for (int i=1;i<=d.nx;++i) for (int j=1;j<=d.ny;++j) {
            double x=ax+(d.i0+i-1)*hx, y=ay+(d.j0+j-1)*hy;
            bool clipped=false;
            double s=cell_area(x,y,hx,hy,&clipped), fraction=s/weight, g=std::sin(x+y);
            if (clipped) ++clipped_count; else if (s==0) ++outside; else ++inside;
            // Zero extension of f=1. Manufactured validation extends 2*sin(x+y)
            // continuously, as explicitly permitted in the assignment.
            double f=o.manufactured ? 2*g : fraction;
            size_t k=d.at(i,j);
            diag[k]=2*ix+2*iy+(1-fraction)/(epsilon*epsilon);
            inv_diag[k]=1.0/diag[k];
            // w = g + u, g=sin(x+y); solve for u with zero outer boundary.
            rhs[k]=f+lap_factor*g;
            local_area+=s;
        }
        d.sum(&local_area,1); area=local_area;
        double counts[3]={double(inside),double(outside),double(clipped_count)};
        d.sum(counts,3);
        inside_cells=static_cast<long long>(counts[0]);
        outside_cells=static_cast<long long>(counts[1]);
        clipped_cells=static_cast<long long>(counts[2]);
    }
    inline double stencil(const std::vector<double> &u,int i,int j) const {
        size_t k=d.at(i,j);
        return diag[k]*u[k]-ix*(u[d.at(i-1,j)]+u[d.at(i+1,j)])
                            -iy*(u[d.at(i,j-1)]+u[d.at(i,j+1)]);
    }
    void apply(std::vector<double> &u,std::vector<double> &v) {
        d.exchange(u);
        for (int i=1;i<=d.nx;++i) for (int j=1;j<=d.ny;++j) {
            size_t k=d.at(i,j);
            v[k]=stencil(u,i,j);
        }
    }
    void apply_with_dots(std::vector<double> &u,std::vector<double> &v,double &pap,double &pp) {
        d.exchange(u);
        double local_pap=0,local_pp=0;
        for (int i=1;i<=d.nx;++i) for (int j=1;j<=d.ny;++j) {
            size_t k=d.at(i,j);
            double value=stencil(u,i,j);
            v[k]=value; local_pap+=u[k]*value; local_pp+=u[k]*u[k];
        }
        pap=local_pap; pp=local_pp;
    }
};

struct Stats {
    int iterations=0,restarts=0,threads=1;
    bool converged=false;
    double seconds=0,update=0,residual=0,relative=0,energy=0,exact_error=0,checksum=0;
};

Stats solve_forkjoin(Problem &a,std::vector<double> &u,std::ofstream *history) {
    Domain &d=a.d;
    std::fill(u.begin(),u.end(),0.0);
    std::vector<double> r=a.rhs,z(d.storage(),0),p(d.storage(),0),ap(d.storage(),0);
    double rho=0, bnorm2=0;
    for (int i=1;i<=d.nx;++i) for (int j=1;j<=d.ny;++j) {
        size_t k=d.at(i,j);
        z[k]=r[k]*a.inv_diag[k]; p[k]=z[k];
        rho+=r[k]*z[k]; bnorm2+=r[k]*r[k];
    }
    double initial[2]={rho,bnorm2}; d.sum(initial,2); rho=initial[0]; bnorm2=initial[1];
    Stats s;
    double previous_energy=0;
    int max_iter=(a.o.m-1)*(a.o.n-1);
    if (a.o.max_iter>0) max_iter=std::min(max_iter,a.o.max_iter);
    if (rho==0) s.converged=true;
    for (int it=1;it<=max_iter && !s.converged;++it) {
        double pap=0,pp=0;
        a.apply_with_dots(p,ap,pap,pp);
        double products[2]={pap,pp}; d.sum(products,2); pap=products[0]; pp=products[1];
        if (!(pap>0) || !std::isfinite(pap)) throw std::runtime_error("PCG breakdown: pAp is not positive");
        double alpha=rho/pap;
        double next_rho=0,rr=0,energy=0;
        for (int i=1;i<=d.nx;++i) for (int j=1;j<=d.ny;++j) {
            size_t k=d.at(i,j);
            u[k]+=alpha*p[k]; r[k]-=alpha*ap[k]; z[k]=r[k]*a.inv_diag[k];
            next_rho+=r[k]*z[k]; rr+=r[k]*r[k];
            energy-=0.5*(a.rhs[k]+r[k])*u[k];
        }
        double sums[3]={next_rho,rr,energy}; d.sum(sums,3);
        next_rho=sums[0]; rr=sums[1]; energy=sums[2]*a.weight;
        s.iterations=it; s.update=std::abs(alpha)*std::sqrt(a.weight*pp);
        s.energy=energy;
        bool restart=energy>previous_energy+512*std::numeric_limits<double>::epsilon()*std::max(1.0,std::abs(previous_energy));
        if (history && d.rank==0) *history<<it<<','<<s.update<<','<<std::sqrt(a.weight*rr)<<','<<energy<<','<<restart<<'\n';
        if (restart) {
            // Restore the last accepted approximation, recompute its true residual.
            for (int i=1;i<=d.nx;++i) for (int j=1;j<=d.ny;++j) {
                size_t k=d.at(i,j); u[k]-=alpha*p[k];
            }
            a.apply(u,ap); rho=0;
            for (int i=1;i<=d.nx;++i) for (int j=1;j<=d.ny;++j) {
                size_t k=d.at(i,j); r[k]=a.rhs[k]-ap[k]; z[k]=r[k]*a.inv_diag[k];
                p[k]=z[k]; rho+=r[k]*z[k];
            }
            d.sum(&rho,1); ++s.restarts;
            if (s.restarts>8) throw std::runtime_error("Repeated PCG functional increases");
            continue;
        }
        previous_energy=energy;
        if (s.update<a.o.tol || next_rho==0) { s.converged=true; break; }
        double beta=next_rho/rho;
        for (int i=1;i<=d.nx;++i) for (int j=1;j<=d.ny;++j) {
            size_t k=d.at(i,j); p[k]=z[k]+beta*p[k];
        }
        rho=next_rho;
    }
    return s;
}

// Trace the actual team used by the persistent solver, outside measured repeats.
struct PlacementRecord {
    int team=0,cpu_start=-1,cpu_end=-1,socket=-1,core=-1,allowed=0;
    std::string cpus;
};
struct PlacementTrace {
    std::vector<PlacementRecord> records;
    PlacementTrace(int capacity):records(capacity) {}
    static int read_int(const std::string &path) {
        std::ifstream in(path.c_str()); int value=-1; in>>value; return value;
    }
    void enter(int tid,int team) {
        PlacementRecord &r=records[tid]; r.team=team;
#ifdef __linux__
        r.cpu_start=sched_getcpu();
        cpu_set_t mask; CPU_ZERO(&mask); sched_getaffinity(0,sizeof(mask),&mask);
        for (int cpu=0;cpu<CPU_SETSIZE;++cpu) if (CPU_ISSET(cpu,&mask)) {
            if (r.allowed++) r.cpus+=';'; r.cpus+=std::to_string(cpu);
        }
        std::string base="/sys/devices/system/cpu/cpu"+std::to_string(r.cpu_start)+"/topology/";
        r.socket=read_int(base+"physical_package_id"); r.core=read_int(base+"core_id");
#endif
    }
    void leave(int tid) {
#ifdef __linux__
        records[tid].cpu_end=sched_getcpu();
#else
        (void)tid;
#endif
    }
    void write(const std::string &prefix,int rank) const {
        std::ofstream out((prefix+".rank"+std::to_string(rank)+".csv").c_str());
        if (!out) throw std::runtime_error("Cannot write placement trace");
        out<<"rank,thread,threads,cpu_start,cpu_end,socket_start,core_start,allowed_count,allowed_cpus\n";
        for (size_t i=0;i<records.size();++i) if (records[i].team) {
            const PlacementRecord &r=records[i];
            out<<rank<<','<<i<<','<<r.team<<','<<r.cpu_start<<','<<r.cpu_end<<','
               <<r.socket<<','<<r.core<<','<<r.allowed<<','<<r.cpus<<'\n';
        }
    }
};

Stats solve_persistent(Problem &a,std::vector<double> &u,std::ofstream *history,
                       PlacementTrace *trace) {
    Domain &d=a.d;
    std::vector<double> r(d.storage(),0),z(d.storage(),0),p(d.storage(),0),ap(d.storage(),0);
    std::fill(u.begin(),u.end(),0.0);
    Stats s;
    double rho=0,bnorm2=0,pap=0,pp=0,next_rho=0,rr=0,energy=0;
    double alpha=0,beta=0,previous_energy=0;
    bool stop=false,restart=false;
    int failure=0;
    const int max_iter=a.o.max_iter>0 ? std::min((a.o.m-1)*(a.o.n-1),a.o.max_iter)
                                     : (a.o.m-1)*(a.o.n-1);
    {
        const int tid=0, team=1;
        if (trace) trace->enter(tid,team);
        for (int i=1;i<=d.nx;++i) for (int j=1;j<=d.ny;++j) {
            const size_t k=d.at(i,j);
            r[k]=a.rhs[k]; z[k]=r[k]*a.inv_diag[k]; p[k]=z[k];
            rho+=r[k]*z[k]; bnorm2+=r[k]*r[k];
        }
        // Only the OpenMP primary thread calls MPI (MPI_THREAD_FUNNELED).
        {
            double sums[2]={rho,bnorm2}; d.sum(sums,2); rho=sums[0]; bnorm2=sums[1];
            if (rho==0) { s.converged=true; stop=true; }
        }
        for (int it=1;it<=max_iter;++it) {
            if (stop || failure) break;
            { pap=0; pp=0; d.exchange(p); }
            for (int i=1;i<=d.nx;++i) for (int j=1;j<=d.ny;++j) {
                const size_t k=d.at(i,j);
                const double value=a.stencil(p,i,j);
                ap[k]=value; pap+=p[k]*value; pp+=p[k]*p[k];
            }
            {
                double sums[2]={pap,pp}; d.sum(sums,2); pap=sums[0]; pp=sums[1];
                if (!(pap>0) || !std::isfinite(pap)) failure=1;
                else alpha=rho/pap;
                next_rho=0; rr=0; energy=0;
            }
            if (failure) break;
            for (int i=1;i<=d.nx;++i) for (int j=1;j<=d.ny;++j) {
                const size_t k=d.at(i,j);
                u[k]+=alpha*p[k]; r[k]-=alpha*ap[k]; z[k]=r[k]*a.inv_diag[k];
                next_rho+=r[k]*z[k]; rr+=r[k]*r[k];
                energy-=0.5*(a.rhs[k]+r[k])*u[k];
            }
            {
                double sums[3]={next_rho,rr,energy}; d.sum(sums,3);
                next_rho=sums[0]; rr=sums[1]; energy=sums[2]*a.weight;
                s.iterations=it; s.update=std::abs(alpha)*std::sqrt(a.weight*pp);
                s.energy=energy;
                restart=energy>previous_energy+512*std::numeric_limits<double>::epsilon()*std::max(1.0,std::abs(previous_energy));
                if (history && d.rank==0) *history<<it<<','<<s.update<<','<<std::sqrt(a.weight*rr)<<','<<energy<<','<<restart<<'\n';
                if (!restart) {
                    previous_energy=energy;
                    if (s.update<a.o.tol || next_rho==0) { s.converged=true; stop=true; }
                    else { beta=next_rho/rho; rho=next_rho; }
                }
            }
            if (stop) break;
            if (restart) {
                for (int i=1;i<=d.nx;++i) for (int j=1;j<=d.ny;++j) {
                    const size_t k=d.at(i,j); u[k]-=alpha*p[k];
                }
                { d.exchange(u); rho=0; }
                for (int i=1;i<=d.nx;++i) for (int j=1;j<=d.ny;++j) {
                    const size_t k=d.at(i,j);
                    ap[k]=a.stencil(u,i,j); r[k]=a.rhs[k]-ap[k];
                    z[k]=r[k]*a.inv_diag[k]; p[k]=z[k]; rho+=r[k]*z[k];
                }
                {
                    d.sum(&rho,1); ++s.restarts;
                    if (s.restarts>8) failure=2;
                }
            } else {
                for (int i=1;i<=d.nx;++i) for (int j=1;j<=d.ny;++j) {
                    const size_t k=d.at(i,j); p[k]=z[k]+beta*p[k];
                }
            }
        }
        if (trace) trace->leave(tid);
    }
    // Exceptions must not cross an OpenMP structured block.
    if (failure==1) throw std::runtime_error("PCG breakdown: pAp is not positive");
    if (failure==2) throw std::runtime_error("Repeated PCG functional increases");
    return s;
}

Stats solve(Problem &a,std::vector<double> &u,std::ofstream *history,PlacementTrace *trace=NULL) {
    if (a.o.kernel=="forkjoin") {
        if (trace) {
            trace->enter(0,1); trace->leave(0);
        }
        return solve_forkjoin(a,u,history);
    }
    return solve_persistent(a,u,history,trace);
}

void verify(Problem &a,std::vector<double> &u,Stats &s) {
    Domain &d=a.d;
    std::vector<double> au(d.storage(),0);
    a.apply(u,au);
    double rr=0,bb=0,energy=0,checksum=0,error=0;
    for (int i=1;i<=d.nx;++i) for (int j=1;j<=d.ny;++j) {
        size_t k=d.at(i,j); double r=a.rhs[k]-au[k];
        rr+=r*r; bb+=a.rhs[k]*a.rhs[k]; energy+=0.5*u[k]*au[k]-a.rhs[k]*u[k];
        checksum+=u[k]; error=std::max(error,std::abs(u[k]));
    }
    double sums[4]={rr,bb,energy,checksum}; d.sum(sums,4);
    s.residual=std::sqrt(a.weight*sums[0]);
    s.relative=std::sqrt(sums[0]/std::max(sums[1],std::numeric_limits<double>::min()));
    s.energy=a.weight*sums[2]; s.checksum=a.weight*sums[3];
    s.exact_error=d.maximum(error);
}

void write_solution(const std::string &path,Problem &a,const std::vector<double> &u) {
    if (path.empty()) return;
    Domain &d=a.d;
    std::vector<double> local;
    for (int i=1;i<=d.nx;++i) for (int j=1;j<=d.ny;++j) local.push_back(u[d.at(i,j)]);
    int meta[4]={d.i0,d.j0,d.nx,d.ny};
    std::vector<int> metadata(4*d.size),counts(d.size),offsets(d.size);
    std::vector<double> all;
    std::copy(meta,meta+4,metadata.begin());
    if (d.rank==0) {
        for (int k=0;k<d.size;++k) {
            counts[k]=metadata[4*k+2]*metadata[4*k+3];
            if (k>0) offsets[k]=offsets[k-1]+counts[k-1];
        }
        all.resize((a.o.m-1)*(a.o.n-1));
    }
    all=local;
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

int main(int argc,char **argv) {
    int rank=0;
    int status=0;
    try {
        Options o=parse(argc,argv);
        int threads=1;
        const char *mode="seq";
        Domain d(o.m,o.n);
        const auto setup_start=std::chrono::steady_clock::now();
        Problem a(o,d);
        const double setup_seconds=d.maximum(std::chrono::duration<double>(std::chrono::steady_clock::now()-setup_start).count());
        std::vector<double> u(d.storage(),0),timings;
        PlacementTrace trace(threads);
        Stats s;
        for (int k=-o.warmups;k<o.repeats;++k) {
            std::ofstream history;
            if (rank==0 && k==o.repeats-1 && !o.history.empty()) {
                history.open(o.history.c_str());
                if (!history) throw std::runtime_error("Cannot write history");
                history<<std::setprecision(17)<<"iteration,update_norm,residual_norm,functional,restart\n";
            }
            d.barrier();
            const auto start=std::chrono::steady_clock::now();
            const bool tracing=!o.placement.empty() && k==-o.warmups;
            s=solve(a,u,history.is_open()?&history:NULL,tracing?&trace:NULL);
            double elapsed=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
            elapsed=d.maximum(elapsed);
            if (tracing) trace.write(o.placement,d.rank);
            if (k>=0 || !s.converged) timings.push_back(elapsed);
            if (!s.converged) break;
        }
        verify(a,u,s);
        std::vector<double> sorted=timings; std::sort(sorted.begin(),sorted.end());
        s.seconds=sorted[sorted.size()/2];
        write_solution(o.solution,a,u);
        if (rank==0) {
            std::ostream *out=&std::cout; std::ofstream result;
            if (!o.result.empty()) {
                result.open(o.result.c_str());
                if (!result) throw std::runtime_error("Cannot write result: "+o.result);
                out=&result;
            }
            *out<<std::setprecision(17)<<"{\"mode\":\""<<mode<<"\",\"revision\":\"review-20261128\",\"kernel\":\""<<o.kernel<<"\",\"m\":"<<o.m<<",\"n\":"<<o.n
                <<",\"ranks\":"<<d.size<<",\"threads\":"<<s.threads<<",\"requested_threads\":"<<threads<<",\"px\":"<<d.px<<",\"py\":"<<d.py
                <<",\"warmups\":"<<o.warmups<<",\"setup_seconds\":"<<setup_seconds
                <<",\"inside_cells\":"<<a.inside_cells<<",\"outside_cells\":"<<a.outside_cells<<",\"clipped_cells\":"<<a.clipped_cells
                <<",\"tol\":"<<o.tol<<",\"epsilon\":"<<a.epsilon<<",\"iterations\":"<<s.iterations
                <<",\"seconds\":"<<s.seconds<<",\"converged\":"<<(s.converged?"true":"false")
                <<",\"update_norm\":"<<s.update<<",\"true_residual\":"<<s.residual
                <<",\"relative_residual\":"<<s.relative<<",\"functional\":"<<s.energy
                <<",\"restarts\":"<<s.restarts<<",\"area\":"<<a.area
                <<",\"checksum\":"<<s.checksum<<",\"manufactured\":"<<(o.manufactured?"true":"false")
                <<",\"exact_error\":";
            if (o.manufactured) *out<<s.exact_error; else *out<<"null";
            *out<<",\"timings\":[";
            for (size_t i=0;i<timings.size();++i) { if(i) *out<<','; *out<<timings[i]; }
            *out<<"]}\n";
        }
        status=s.converged?0:3;
    } catch (const std::exception &e) {
        if (rank==0) std::cerr<<"Error: "<<e.what()<<'\n';
        status=2;
    }
    return status;
}
