#pragma once
#include <chrono>
#include <iomanip>
#include <fstream>
#include <string>
#include <stdexcept>

// Only the initial thread advances the timer. Each interval has exactly one owner.
enum Phase { INIT, COEFF, START, APPLY, UPDATE, DIR, RESTART, REDUCE, PACK,
             HALO, GLOBAL, H2D, D2H, CHECK_APPLY, CHECK, FINISH, PHASES };
struct Profile {
    typedef std::chrono::steady_clock Clock;
    Clock::time_point begin, last;
    Phase phase;
    double seconds[PHASES], pcg, memory, capacity;
    std::string device, bus;
    Profile():begin(Clock::now()),last(begin),phase(INIT),seconds{},pcg(0),memory(0),capacity(0) {}
    void mark(Phase next) {
        Clock::time_point now=Clock::now();
        seconds[phase]+=std::chrono::duration<double>(now-last).count();
        phase=next; last=now;
    }
    double elapsed() const { return std::chrono::duration<double>(last-begin).count(); }
};
static Profile profile;
struct TimedScope {
    Phase previous;
    explicit TimedScope(Phase p):previous(profile.phase) { profile.mark(p); }
    ~TimedScope() { profile.mark(previous); }
};
#ifdef PROFILE_RUN
#define PHASE(p) profile.mark(p)
#define TIMER(p) TimedScope timer(p)
#else
#define PHASE(p) ((void)0)
#define TIMER(p) ((void)0)
#endif
