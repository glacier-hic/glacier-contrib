// smooth_iss.cu -- the expectation of iSS's sampled primaries on a (mass, y, pT, phi) grid, for
// pyfnohydro3d.smooth_iss (which compiles this file with nvcc at first use).
//
// iSS (FSSW, MC_sampling 4) draws from each surface cell a yield N = max(0, N_eq + dN_bulk) and
// gives every hadron a momentum with the weight
//     f0(p.u) (p.dsigma)_+ clip((1 + delta f)/2, 0, 1),
// delta f from the 22-moment coefficients.  Its expectation is therefore, per cell,
//     dN/(d^3p/E) = N * weight(p) / Z,   Z = int d^3p/E weight(p).
// norm() computes N/Z per cell and mass, dens() sums the cells on the grid.  Nine cells in ten
// give nothing at a grid point (their fluid moves elsewhere): peak() finds the largest term per
// (mass, y, pT), and dens() leaves out the terms below exp(-SKIP) of it by their exponent alone.
#include <cuda_runtime.h>
#include <algorithm>
#include <cfloat>
#include <vector>

// a million terms of exp(-18) = 1.5e-8 of the largest are 1.5 % of that one term, and hundreds
// of cells are near the largest
#define SKIP 18.f
#define STRETCH 8192                                         // cells of one block of dens()

struct Cell {
    float eta, T;
    float u0, u1, u2, u3;                                    // u^mu, Milne orthonormal
    float d0, d1, d2, d3;                                    // tau dsigma_mu (covariant)
    float p00, p01, p02, p03, p11, p12, p13, p22, p23, p33;  // pi^{mu nu} (0 without shear)
    float Pi;                                                // bulk pressure (0 without bulk)
    float cs;                                                // delta f's shear coefficient
    float c2, c12;                                           // bulk: m^2 c2 + (p.u)^2 c12
};

// (pt, px, py, pz): the momentum in the cell's frame at eta_s; E = p.u, f0 = f0(E)
// sg: +1 fermion, -1 boson, 0 Boltzmann
__device__ inline float weight(const Cell &c, float pt, float px, float py, float pz, float m,
                               float sg, float E, float f0) {
    float pds = pt*c.d0 + px*c.d1 + py*c.d2 + pz*c.d3;
    if (pds <= 0.f) return 0.f;
    float W = pt*pt*c.p00 + px*px*c.p11 + py*py*c.p22 + pz*pz*c.p33
            + 2.f*(-pt*(px*c.p01 + py*c.p02 + pz*c.p03)
                   + px*py*c.p12 + px*pz*c.p13 + py*pz*c.p23);
    float df = (1.f - sg*f0)*(W*c.cs + c.Pi*(c.c2*m*m + c.c12*E*E));
    return f0*pds*fminf(1.f, fmaxf(0.f, 0.5f*(1.f + df)));
}

// what the size of a term follows from: exp(+-eta_s), 1/T, u^tau, u^eta, |u^perp|; and L[cell*nm + k], the
// logarithm of the rest without the momentum's size
struct Hot {
    float ep, em, b, u0, u3, uT, pad[2];
};

// A[cell*nm + k] = N[cell*nm + k] / Z; the Z integral in the cell's rest frame, where f0 depends
// on |p| only
__global__ void norm(const Cell *C, const float *N, float *A, float *L, Hot *H, int n, int nm, const float *M,
                     const float *S, const float *P, const float *WP, int np, const float *D,
                     const float *WD, int nd) {
    int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= n) return;
    Cell c = C[i];
    float g1 = 1.f/(1.f + c.u0);
    H[i] = {expf(c.eta), expf(-c.eta), 1.f/c.T, c.u0, c.u3, sqrtf(c.u1*c.u1 + c.u2*c.u2), {0.f, 0.f}};
    float area = fabsf(c.d0) + fabsf(c.d1) + fabsf(c.d2) + fabsf(c.d3);
    for (int k = 0; k < nm; k++) {
        float yield = N[i*nm + k];
        if (yield <= 0.f) { A[i*nm + k] = 0.f; L[i*nm + k] = -FLT_MAX; continue; }
        float z = 0.f;
        for (int a = 0; a < np; a++) {
            float p = P[k*np + a], E = sqrtf(p*p + M[k]*M[k]), s = 0.f;
            float f0 = 1.f/(expf(E/c.T) + S[k]);
            for (int b = 0; b < nd; b++) {
                float x = p*D[3*b], y = p*D[3*b + 1], w = p*D[3*b + 2];
                float up = c.u1*x + c.u2*y + c.u3*w, q = up*g1 + E;
                s += WD[b]*weight(c, c.u0*E + up, x + q*c.u1, y + q*c.u2, w + q*c.u3, M[k], S[k],
                                  E, f0);
            }
            z += WP[k*np + a]*p*p/E*s;
        }
        A[i*nm + k] = z > 0.f ? yield/z : 0.f;
        L[i*nm + k] = z > 0.f ? logf(yield/z*area) : -FLT_MAX;
    }
}

// The largest logarithm of a term per (mass, y, pT), over the cells and phi: the block's threads
// share the cells.
__global__ void peak(const Hot *H, const float *L, const int *lo, const int *hi, const float *Yg,
                     const float *Q, int nq, const float *M, int nm, float *top) {
    int iy = blockIdx.x/nq, iq = blockIdx.x%nq;
    float q = Q[iq], y = Yg[iy], ey = expf(y), ry = 1.f/ey, best[32];
    for (int k = 0; k < nm; k++) best[k] = -FLT_MAX;
    for (int i = lo[iy] + threadIdx.x; i < hi[iy]; i += blockDim.x) {
        Hot h = H[i];
        float e = ey*h.em, r = ry*h.ep;
        float a = 0.5f*((e + r)*h.u0 - (e - r)*h.u3), b = q*h.uT;
        for (int k = 0; k < nm; k++)
            best[k] = fmaxf(best[k], L[i*nm + k] - (sqrtf(q*q + M[k]*M[k])*a - b)*h.b);
    }
    // CUDA has no atomicMax for floats: compare and swap
    for (int k = 0; k < nm; k++) {
        float *at = top + blockIdx.x*nm + k, seen = *(volatile float *)at;
        while (best[k] > seen) {
            float was = __int_as_float(atomicCAS((int *)at, __float_as_int(seen),
                                                 __float_as_int(best[k])));
            if (was == seen) break;
            seen = was;
        }
    }
}

// One block per (y, stretch of STRETCH cells, 32 angles), one thread per (mass, pT): a cell is read
// from memory once for all of them.  A thread goes on to its next cell that counts, then does the
// angles together.  part: the stretches' sums, which total() adds.
__global__ void dens(const Cell *C, const Hot *H, const float *A, const float *L, const float *top,
                     const int *lo, const int *hi, const float *Yg, int ny, const float *Q, int nq,
                     const float *M, const float *S, int nm, const float *cp, const float *sp,
                     int nb, float *part) {
    int t = threadIdx.x;
    if (t >= nm*nq) return;
    int k = t/nq, iq = t%nq, ib = blockIdx.x%nb, iy = (blockIdx.x/nb)%ny, is = blockIdx.x/nb/ny;
    int i = lo[iy] + is*STRETCH - 1, end = min(hi[iy], i + 1 + STRETCH);
    float q = Q[iq], m = M[k], sg = S[k], mT = sqrtf(q*q + m*m);
    float ey = 0.5f*mT*expf(Yg[iy]), ry = 0.5f*mT*expf(-Yg[iy]);
    float least = top[(iy*nq + iq)*nm + k] - SKIP;
    float sum[32];
    #pragma unroll
    for (int f = 0; f < 32; f++) sum[f] = 0.f;
    while (true) {
        float pt = 0.f, pz = 0.f;
        while (++i < end) {
            const Hot &h = H[i];
            float e = ey*h.em, r = ry*h.ep;
            pt = e + r; pz = e - r;
            if (L[i*nm + k] - (pt*h.u0 - pz*h.u3 - q*h.uT)*h.b > least) break;
        }
        if (i >= end) break;
        const Cell &c = C[i];
        // the parts of p.u, p.dsigma and p.pi.p without phi, with cos and with sin
        float b = H[i].b, a = A[i*nm + k], bulk = c.c2*m*m;
        float E0 = pt*c.u0 - pz*c.u3, Ec = -q*c.u1, Es = -q*c.u2;
        float D0 = pt*c.d0 + pz*c.d3, Dc = q*c.d1, Ds = q*c.d2;
        float W0 = pt*pt*c.p00 + pz*pz*c.p33 - 2.f*pt*pz*c.p03;
        float Wc = 2.f*q*(pz*c.p13 - pt*c.p01), Ws = 2.f*q*(pz*c.p23 - pt*c.p02);
        float Wcc = q*q*c.p11, Wss = q*q*c.p22, Wcs = 2.f*q*q*c.p12;
        float Pi = c.Pi, cs = c.cs, c12 = c.c12;
        #pragma unroll
        for (int f = 0; f < 32; f++) {
            float x = cp[ib*32 + f], y = sp[ib*32 + f];
            float E = E0 + x*Ec + y*Es, pds = fmaxf(0.f, D0 + x*Dc + y*Ds);
            float f0 = 1.f/(expf(E*b) + sg);
            float W = W0 + x*(Wc + x*Wcc + y*Wcs) + y*(Ws + y*Wss);
            float df = (1.f - sg*f0)*(W*cs + Pi*(bulk + c12*E*E));
            sum[f] += a*f0*pds*fminf(1.f, fmaxf(0.f, 0.5f*(1.f + df)));
        }
    }
    float *o = part + ((((size_t)is*nm + k)*nq + iq)*ny + iy)*nb*32 + ib*32;
    #pragma unroll
    for (int f = 0; f < 32; f++) o[f] = sum[f];
}

// out(mass, pT, y, phi): the sum over the stretches; phi padded to a multiple of 32 in part
__global__ void total(const float *part, int ns, size_t n, int nf, int nb, double *out) {
    size_t a = (size_t)blockIdx.x*blockDim.x + threadIdx.x;
    if (a >= n*nf) return;
    double s = 0.;
    for (int is = 0; is < ns; is++) s += part[((size_t)is*n + a/nf)*nb*32 + a%nf];
    out[a] = s;
}

namespace {
struct Buffers {                                             // frees whatever was allocated
    void *p[20];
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

extern "C" int smooth_iss_max_masses() { return 32; }        // peak()'s best[]
extern "C" int smooth_iss_max_threads() { return 1024; }     // nm*nq, one block of dens()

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
    int nb = (nf + 31)/32, ns = 1;                           // blocks of 32 angles, of cells
    for (int y = 0; y < ny; y++) ns = std::max(ns, (hi[y] - lo[y] + STRETCH - 1)/STRETCH);
    std::vector<float> c(nb*32, 1.f), s(nb*32, 0.f);
    std::copy(cp, cp + nf, c.begin());
    std::copy(sp, sp + nf, s.begin());
    const float *Q_ = b.up(Q, nq), *cp_ = b.up(c.data(), c.size()), *sp_ = b.up(s.data(), s.size());
    const int *lo_ = b.up(lo, ny), *hi_ = b.up(hi, ny);
    float *A = b.get<float>((size_t)n*nm), *L = b.get<float>((size_t)n*nm);
    Hot *H = b.get<Hot>(n);
    std::vector<float> none((size_t)ny*nq*nm, -FLT_MAX);
    float *top = b.up(none.data(), none.size());
    size_t no = (size_t)nm*nq*ny*nf;
    double *o = b.get<double>(no);
    float *part = b.get<float>((size_t)ns*nm*nq*ny*nb*32);
    if (b.err != cudaSuccess) return b.err;
    norm<<<(n + 255)/256, 256>>>(C, N_, A, L, H, n, nm, M_, S_, P_, WP_, np, D_, WD_, nd);
    peak<<<ny*nq, 256>>>(H, L, lo_, hi_, Y_, Q_, nq, M_, nm, top);
    dens<<<ns*ny*nb, nm*nq>>>(C, H, A, L, top, lo_, hi_, Y_, ny, Q_, nq, M_, S_, nm, cp_, sp_, nb,
                              part);
    total<<<(no + 255)/256, 256>>>(part, ns, no/nf, nf, nb, o);
    cudaError_t e = cudaMemcpy(out, o, no*sizeof(double), cudaMemcpyDeviceToHost);
    return e != cudaSuccess ? e : cudaGetLastError();
}
