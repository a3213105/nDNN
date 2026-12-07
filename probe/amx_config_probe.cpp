// Empirical AMX 2D-tile config + geometry probe.
// Single slab: A[M=8][K=8] x B[N=8][K=8] -> C[M][N].
// Forks a child per width-unit combo so a HW-faulting config doesn't kill the sweep.
// Tests whether the colb field is in BYTES or 16-BYTE units, and whether C is [m][n] or [n][m].
#include "ndnn/amx.hpp"
#include "ndnn/types.hpp"
#include <cstdio>
#include <cmath>
#include <cstring>
#include <vector>
#include <unistd.h>
#include <sys/wait.h>

using namespace ndnn;

static const int M = 8, N = 8, K = 8;  // one slab, 4 k-pairs

// ws: 1 => colb in bytes, 16 => colb in 16-byte units
static void child(int ws) {
    std::vector<bf16> A(M*K), B0((K/2)*N*2), C(M*N, -1.f);
    std::vector<double> R(M*N);
    for (int m=0;m<M;m++)for(int k=0;k<K;k++){ double v=(double)(100*m+k+1); A[m*K+k]=f2bf16u((float)v);}
    for (int n=0;n<N;n++)for(int k=0;k<K;k++){ double v=(double)(10*n+k+1);
        int kp=k/2; B0[kp*N*2+n*2+(k&1)] = f2bf16u((float)v); }
    for (int m=0;m<M;m++)for(int n=0;n<N;n++){ double s=0;for(int k=0;k<K;k++) s+=(double)A[m*K+k]*(double)B0[((k/2)*N*2)+ n*2+(k&1)]; R[m*N+n]=s;}

    if (!amx::worker_ready()) { printf("[ws=%2d] noamx\n", ws); _exit(9); }
    amx::tileconfig_t tc{};
    tc.palette_id = 1;
    // A=tile0 [M rows][K*2 B]  ; B=tile1 [K/2 rows][N*4 B] ; C=tile2 [M rows][N*4 B]
    tc.rows[0]=M;      tc.colb[0]=(K*2)/ws;
    tc.rows[1]=K/2;    tc.colb[1]=(N*4)/ws;
    tc.rows[2]=M;      tc.colb[2]=(N*4)/ws;
    amx::configure(tc);
    _tile_zero(2);
    _tile_loadd(0, A.data(), K*2);
    _tile_loadd(1, B0.data(), N*4);
    _tile_dpbf16ps(2,0,1);
    _tile_stored(2, C.data(), N*4);

    bool direct=true, trans=true;
    for(int m=0;m<M;m++)for(int n=0;n<N;n++){
        if (std::abs((double)C[m*N+n]-R[m*N+n]) > 0.5 + 0.05*std::abs(R[m*N+n])) direct=false;
        if (std::abs((double)C[m*N+n]-R[n*N+m]) > 0.5 + 0.05*std::abs(R[n*N+m])) trans=false;
    }
    int nonzero=0; for(auto &x:C) if(x!=0) nonzero++;
    printf("[ws=%2d] C00=%g R(0,0)=%g R(0,1)=%g    direct=%d trans=%d nonzero=%d\n",
           ws,(double)C[0],R[0],R[1],(int)direct,(int)trans,nonzero);
    _exit(0);
}

int main() {
    printf("AMX width-unit probe  M=%d N=%d K=%d\n", M, N, K);
    for (int ws : {1, 16}) {
        pid_t pid = fork();
        if (pid==0) child(ws);
        else { int st=0; waitpid(pid,&st,0); if(WIFSIGNALED(st)) printf("[ws=%2d] SIGNAL=%d\n", ws, WTERMSIG(st)); }
    }
    return 0;
}
