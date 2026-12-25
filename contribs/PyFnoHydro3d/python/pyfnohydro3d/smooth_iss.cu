// smooth_iss.cu -- the expectation of iSS's sampled primaries on a (mass, y, pT, phi) grid, for
// pyfnohydro3d.smooth_iss (which compiles this file with nvcc at first use).
//
// iSS (FSSW, MC_sampling 4) draws from each surface cell a yield N = max(0, N_eq + dN_bulk) and
// gives every hadron a momentum with the weight
//     f0(p.u) (p.dsigma)_+ clip((1 + delta f)/2, 0, 1),
// delta f from the 22-moment coefficients.  Its expectation is therefore, per cell,
//     dN/(d^3p/E) = N * weight(p) / Z,   Z = int d^3p/E weight(p).
// norm() computes N/Z per cell and mass, dens() sums the cells on the grid.
#include <cuda_runtime.h>

struct Cell {
    float eta, T;
    float u0, u1, u2, u3;                                    // u^mu, Milne orthonormal
    float d0, d1, d2, d3;                                    // tau dsigma_mu (covariant)
    float p00, p01, p02, p03, p11, p12, p13, p22, p23, p33;  // pi^{mu nu} (0 without shear)
    float Pi;                                                // bulk pressure (0 without bulk)
    float cs;                                                // delta f's shear coefficient
    float c2, c12;                                           // bulk: m^2 c2 + (p.u)^2 c12
};

// (pt, px, py, pz): the momentum in the cell's frame at eta_s
// sg: +1 fermion, -1 boson, 0 Boltzmann
__device__ inline float weight(const Cell &c, float pt, float px, float py, float pz, float m,
                               float sg) {
    float pds = pt*c.d0 + px*c.d1 + py*c.d2 + pz*c.d3;
    if (pds <= 0.f) return 0.f;
    float E = pt*c.u0 - px*c.u1 - py*c.u2 - pz*c.u3;
    float f0 = 1.f/(expf(E/c.T) + sg);
    float W = pt*pt*c.p00 + px*px*c.p11 + py*py*c.p22 + pz*pz*c.p33
            + 2.f*(-pt*(px*c.p01 + py*c.p02 + pz*c.p03)
                   + px*py*c.p12 + px*pz*c.p13 + py*pz*c.p23);
    float df = (1.f - sg*f0)*(W*c.cs + c.Pi*(c.c2*m*m + c.c12*E*E));
    return f0*pds*fminf(1.f, fmaxf(0.f, 0.5f*(1.f + df)));
}

// A[cell*nm + k] = N[cell*nm + k] / Z; the Z integral in the cell's rest frame
__global__ void norm(const Cell *C, const float *N, float *A, int n, int nm, const float *M,
                     const float *S, const float *P, const float *WP, int np, const float *D,
                     const float *WD, int nd) {
    int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= n) return;
    Cell c = C[i];
    float g1 = 1.f/(1.f + c.u0);
    for (int k = 0; k < nm; k++) {
        float yield = N[i*nm + k];
        if (yield <= 0.f) { A[i*nm + k] = 0.f; continue; }
        float z = 0.f;
        for (int a = 0; a < np; a++) {
            float p = P[k*np + a], E = sqrtf(p*p + M[k]*M[k]), s = 0.f;
            for (int b = 0; b < nd; b++) {
                float x = p*D[3*b], y = p*D[3*b + 1], w = p*D[3*b + 2];
                float up = c.u1*x + c.u2*y + c.u3*w, q = up*g1 + E;
                s += WD[b]*weight(c, c.u0*E + up, x + q*c.u1, y + q*c.u2, w + q*c.u3, M[k], S[k]);
            }
            z += WP[k*np + a]*p*p/E*s;
        }
        A[i*nm + k] = z > 0.f ? yield/z : 0.f;
    }
}

// one block per (y, pT), one thread per (mass, phi); the cells lo[y]..hi[y] (sorted in eta_s)
__global__ void dens(const Cell *C, const float *A, const int *lo, const int *hi, const float *Yg,
                     int ny, const float *Q, int nq, const float *M, const float *S, int nm,
                     const float *cp, const float *sp, int nf, double *out) {
    int t = threadIdx.x;
    if (t >= nm*nf) return;
    int k = t/nf, f = t%nf, iy = blockIdx.x/nq, iq = blockIdx.x%nq;
    float q = Q[iq], m = M[k], mT = sqrtf(q*q + m*m), px = q*cp[f], py = q*sp[f];
    double tot = 0.;
    float part = 0.f;                                        // float partial sums of 512 cells
    for (int i = lo[iy]; i < hi[iy]; i++) {
        float a = A[i*nm + k];
        if (a > 0.f) {
            const Cell &c = C[i];
            float e = expf(Yg[iy] - c.eta), r = 1.f/e;
            part += a*weight(c, 0.5f*mT*(e + r), px, py, 0.5f*mT*(e - r), m, S[k]);
        }
        if ((i & 511) == 0) { tot += part; part = 0.f; }
    }
    out[(((size_t)k*nq + iq)*ny + iy)*nf + f] = tot + part;
}

namespace {
struct Buffers {                                             // frees whatever was allocated
    void *p[16];
    int n = 0;
    ~Buffers() { for (int i = 0; i < n; i++) cudaFree(p[i]); }
    template <class T> T *get(size_t count) {
        void *d = nullptr;
        if (err == cudaSuccess) err = cudaMalloc(&d, count*sizeof(T));
        if (err == cudaSuccess) p[n++] = d;
        return static_cast<T *>(d);
    }
    template <class T> T *up(const T *h, size_t count) {
        T *d = get<T>(count);
        if (err == cudaSuccess) err = cudaMemcpy(d, h, count*sizeof(T), cudaMemcpyHostToDevice);
        return d;
    }
    cudaError_t err = cudaSuccess;
};
}

extern "C" int smooth_iss_max_threads() { return 1024; }     // nm*nf, one block of dens()

// 0, or CUDA's error code
extern "C" int smooth_iss(const float *cells, int n, const float *N, const float *M, const float *S,
                          int nm, const float *P, const float *WP, int np, const float *D,
                          const float *WD, int nd, const float *Yg, const int *lo, const int *hi,
                          int ny, const float *Q, int nq, const float *cp, const float *sp, int nf,
                          double *out) {
    Buffers b;
    const Cell *C = reinterpret_cast<const Cell *>(b.up(cells, (size_t)n*(sizeof(Cell)/4)));
    const float *N_ = b.up(N, (size_t)n*nm), *M_ = b.up(M, nm), *S_ = b.up(S, nm);
    const float *P_ = b.up(P, (size_t)nm*np), *WP_ = b.up(WP, (size_t)nm*np);
    const float *D_ = b.up(D, 3*(size_t)nd), *WD_ = b.up(WD, nd), *Y_ = b.up(Yg, ny);
    const float *Q_ = b.up(Q, nq), *cp_ = b.up(cp, nf), *sp_ = b.up(sp, nf);
    const int *lo_ = b.up(lo, ny), *hi_ = b.up(hi, ny);
    float *A = b.get<float>((size_t)n*nm);
    size_t no = (size_t)nm*nq*ny*nf;
    double *o = b.get<double>(no);
    if (b.err != cudaSuccess) return b.err;
    norm<<<(n + 255)/256, 256>>>(C, N_, A, n, nm, M_, S_, P_, WP_, np, D_, WD_, nd);
    dens<<<ny*nq, nm*nf>>>(C, A, lo_, hi_, Y_, ny, Q_, nq, M_, S_, nm, cp_, sp_, nf, o);
    cudaError_t e = cudaMemcpy(out, o, no*sizeof(double), cudaMemcpyDeviceToHost);
    return e != cudaSuccess ? e : cudaGetLastError();
}
