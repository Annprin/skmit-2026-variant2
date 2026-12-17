#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <omp.h>
#include <sched.h>
#include <unistd.h>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

int integer_file(const std::string &path) {
    int value=-1; std::ifstream file(path.c_str()); file>>value; return value;
}
int main(int argc,char **argv) {
    if(argc<2) return 2;
    omp_set_dynamic(0);
    int duration=argc>2?std::atoi(argv[2]):150;
    std::vector<std::string> rows(omp_get_max_threads());
#pragma omp parallel
    {
        const int tid=omp_get_thread_num(), count=omp_get_num_threads();
        cpu_set_t mask; CPU_ZERO(&mask); sched_getaffinity(0,sizeof(mask),&mask);
        int start=sched_getcpu(), last=start, migrations=0, allowed=0;
        std::ostringstream cpus;
        for(int cpu=0;cpu<CPU_SETSIZE;++cpu) if(CPU_ISSET(cpu,&mask)) {
            if(allowed++) cpus<<';'; cpus<<cpu;
        }
        const auto until=std::chrono::steady_clock::now()+std::chrono::milliseconds(duration);
        volatile double value=tid+0.25;
        do {
            for(int k=0;k<1000;++k) value=std::sin(value)+0.1;
            int now=sched_getcpu(); if(now!=last) ++migrations; last=now;
        } while(std::chrono::steady_clock::now()<until);
        std::string base="/sys/devices/system/cpu/cpu"+std::to_string(start)+"/topology/";
        const char *rank=std::getenv("OMPI_COMM_WORLD_RANK");
        std::ostringstream out;
        out<<(rank?rank:"0")<<','<<tid<<','<<count<<','<<start<<','<<last<<','
           <<integer_file(base+"physical_package_id")<<','<<integer_file(base+"core_id")<<','
           <<allowed<<','<<cpus.str()<<','<<migrations<<'\n';
        rows[tid]=out.str();
    }
    std::ofstream out(argv[1]); if(!out) return 3;
    out<<"rank,thread,threads,cpu_start,cpu_end,socket_start,core_start,allowed_count,allowed_cpus,migrations\n";
    for(size_t i=0;i<rows.size();++i) out<<rows[i];
}
