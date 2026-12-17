// One complete run per process. Write the timings only after MPI_Finalize.
int main(int argc,char **argv) {
    profile=Profile();
    int rank=0, ranks=1, px=1, py=1;
    const char *mode="seq";
#ifdef USE_MPI
    int support=0;
    MPI_Init_thread(&argc,&argv,MPI_THREAD_FUNNELED,&support);
    if (support<MPI_THREAD_FUNNELED) MPI_Abort(MPI_COMM_WORLD,2);
    MPI_Comm_rank(MPI_COMM_WORLD,&rank);
    MPI_Comm_size(MPI_COMM_WORLD,&ranks);
    mode="mpi";
#endif
#ifdef _OPENMP
    omp_set_dynamic(0);
    mode=ranks>1 ? "hybrid" : "omp";
#endif
    bool finalized=false;
    try {
        Options o=parse(argc,argv);
        if (o.result.empty() || o.kernel!="persistent" || !o.history.empty() ||
            !o.placement.empty() || o.repeats!=1 || o.warmups!=0)
            throw std::runtime_error("Profile requires --result PREFIX --repeats 1 --warmups 0");
        Stats s;
        {
            Domain d(o.m,o.n); px=d.px; py=d.py;
#ifdef __CUDACC__
            mode="cuda";
            run_cuda(o,d,s);
#else
            Problem a(o,d);
            std::vector<double> u(d.storage(),0);
            d.barrier();
            PHASE(INIT);
            const double before=profile.elapsed();
            s=solve_persistent(a,u,NULL,NULL);
            PHASE(FINISH);
            profile.pcg=profile.elapsed()-before;
            verify(a,u,s);
            PHASE(FINISH);
            write_solution(o.solution,a,u);
#endif
#ifdef USE_MPI
            MPI_Comm_free(&d.comm);
#endif
        }
#ifdef USE_MPI
        MPI_Finalize();
#endif
        finalized=true;
        PHASE(FINISH);
        std::ofstream out((o.result+".rank"+std::to_string(rank)+".json").c_str());
        if (!out) throw std::runtime_error("Cannot write profile");
        out<<std::setprecision(17)<<"{\"mode\":\""<<mode<<"\",\"rank\":"<<rank
           <<",\"ranks\":"<<ranks<<",\"threads\":"<<s.threads<<",\"px\":"<<px<<",\"py\":"<<py
           <<",\"m\":"<<o.m<<",\"n\":"<<o.n<<",\"limit\":"<<o.max_iter<<",\"tol\":"<<o.tol
           <<",\"iterations\":"<<s.iterations<<",\"converged\":"<<(s.converged?"true":"false")
           <<",\"restarts\":"<<s.restarts<<",\"checksum\":"<<s.checksum
           <<",\"relative_residual\":"<<s.relative<<",\"update_norm\":"<<s.update
           <<",\"energy\":"<<s.energy<<",\"max_abs_u\":"<<s.exact_error
           <<",\"device\":\""<<profile.device<<"\",\"pci\":\""<<profile.bus<<"\""
           <<",\"bytes\":"<<profile.memory<<",\"capacity\":"<<profile.capacity
           <<",\"pcg\":"<<profile.pcg<<",\"total\":"<<profile.elapsed();
        const char *names[]={"init","coeff","start","apply","update","direction","restart",
            "reduce","pack","halo","global","h2d","d2h","verify_apply","verify","finish"};
        for (int i=0;i<PHASES;++i) out<<",\""<<names[i]<<"\":"<<profile.seconds[i];
        out<<"}\n";
        if (!out || !(s.converged || (o.max_iter>0 && s.iterations==o.max_iter))) return 3;
        return 0;
    } catch (const std::exception &e) {
        std::cerr<<"rank "<<rank<<": "<<e.what()<<std::endl;
#ifdef USE_MPI
        if (!finalized) MPI_Abort(MPI_COMM_WORLD,2);
#else
        (void)finalized;
#endif
        return 2;
    }
}
