#pragma once

#include "Renderer/GPUDataStructures.h"

namespace Pale::Mls {

constexpr unsigned maxCandidates = 32;

struct Options {
    float weight = 0.f;
    float eta = 0.25f;
    float radiusScale = 1.f;
    unsigned candidates = maxCandidates;
    unsigned interval = 50;
    bool alignSigns = false;
    bool diagnostics = false;
    bool includeEmitters = false;

    bool active() const { return weight > 0.f || diagnostics; }
};

enum Status : unsigned { Valid, Emitter, InvalidGeometry, Sparse, LowSupport, Collinear, IllConditioned, StatusCount };

struct Frame {
    float3 p, u, v, n;
    float radius;

    float3 local(const float3& a) const {
        return {dot(u, a), dot(v, a), dot(n, a)};
    }
    float3 world(const float3& a) const {
        return u * a.x() + v * a.y() + n * a.z();
    }
};

inline Frame frame(const Point& p, float radiusScale, bool includeEmitters = false) {
    // PALE keeps orthonormal tangents and physical radii even with log-scale Adam.
    Frame f{p.position, p.tanU, p.tanV, cross(p.tanU, p.tanV), 0.f};
    if (!includeEmitters && p.isEmissive()) return f;
    const float h = 3.f * sycl::sqrt(p.scale.x() * p.scale.y()) * radiusScale;
    if (p.scale.x() > 0.f && p.scale.y() > 0.f && h > 0.f && sycl::isfinite(h) &&
        sycl::isfinite(dot(f.p, f.p)) && sycl::fabs(dot(f.n, f.n) - 1.f) < 1.e-3f &&
        sycl::fabs(dot(f.u, f.u) - 1.f) < 1.e-3f && sycl::fabs(dot(f.v, f.v) - 1.f) < 1.e-3f)
        f.radius = h;
    return f;
}

struct Member {
    float3 x, m;
    float sign, weight;
};

// Called with identical, immutable frames on both passes. Membership, signs,
// weights, anchor axes and h are detached. Both endpoints of x remain live.
inline bool sample(const Frame& anchor, const Frame& other, bool alignSigns, Member& s) {
    if (other.radius == 0.f) return false;
    s.x = anchor.local(other.p - anchor.p) / anchor.radius;
    const float d2 = dot(s.x, s.x);
    if (!(d2 <= 1.f)) return false;
    s.m = anchor.local(other.n);
    s.sign = alignSigns && s.m.z() < 0.f ? -1.f : 1.f;
    s.m *= s.sign;
    if (!(s.m.z() > 0.7f)) return false;
    const float offset = 0.5f * (s.x.z() + dot(s.x, s.m));
    // A flipped normal alone is ambiguous on thin objects. Only admit
    // flipped samples within a narrow common-sheet offset.
    if (s.sign < 0.f && sycl::fabs(offset) > 0.05f) return false;
    const float t = (s.m.z() - 0.7f) / 0.3f;
    s.weight = sycl::exp(-2.f * d2 - 12.5f * offset * offset) * t * t;
    return s.weight > 0.f;
}

struct Patch {
    float theta[6]{};
    float invWeight = 0.f;
    float support = 0.f;
    Status status = InvalidGeometry;
};

struct NormalEquations {
    float h[21]{};
    float rhs[6]{};

    float& entry(int r, int c) { return h[r * (r + 1) / 2 + c]; }

    void add(const Member& s, float eta) {
        const float u = s.x.x(), v = s.x.y(), z = s.x.z();
        const float b[] = {1.f, u, v, 0.5f*u*u, u*v, 0.5f*v*v};
        const float du[] = {0.f, 1.f, 0.f, u, v, 0.f};
        const float dv[] = {0.f, 0.f, 1.f, 0.f, u, v};
        const float m = eta * s.m.z();
        for (int r = 0; r < 6; ++r) {
            rhs[r] += s.weight * (z*b[r] - m*(s.m.x()*du[r] + s.m.y()*dv[r]));
            for (int c = 0; c <= r; ++c)
                entry(r,c) += s.weight * (b[r]*b[c] + m*s.m.z()*(du[r]*du[c] + dv[r]*dv[c]));
        }
    }

    // The common normalization cancels in H theta = y. Factor in-place
    // without damping, then solve L t = y and L^T theta = t.
    bool solve(float* theta) {
        float scale = 0.f;
        for (int r = 0; r < 6; ++r) scale = sycl::fmax(scale, entry(r,r));
        for (int r = 0; r < 6; ++r) {
            float t = rhs[r];
            for (int c = 0; c <= r; ++c) {
                float a = entry(r,c);
                for (int k = 0; k < c; ++k) a -= entry(r,k) * entry(c,k);
                if (r == c) {
                    if (!sycl::isfinite(a) || !(a > 1.e-6f * scale)) return false;
                    entry(r,r) = sycl::sqrt(a);
                } else {
                    entry(r,c) = a / entry(c,c);
                    t -= entry(r,c) * theta[c];
                }
            }
            theta[r] = t / entry(r,r);
        }
        for (int r = 5; r >= 0; --r) {
            float t = theta[r];
            for (int c = r+1; c < 6; ++c) t -= entry(c,r) * theta[c];
            theta[r] = t / entry(r,r);
            if (!sycl::isfinite(theta[r])) return false;
        }
        return true;
    }
};

inline Patch fit(const Frame* frames, const unsigned* ids, const Options& options) {
    Patch patch;
    const auto& anchor = frames[ids[0]];
    if (anchor.radius == 0.f) return patch;
    NormalEquations system;
    unsigned members = 0;
    float w = 0.f, w2 = 0.f;
    for (unsigned k = 0; k < options.candidates && ids[k] != UINT32_MAX; ++k) {
        Member s;
        if (!sample(anchor, frames[ids[k]], options.alignSigns, s)) continue;
        ++members;
        w += s.weight;
        w2 += s.weight * s.weight;
        system.add(s, options.eta);
    }
    if (members < 6) {
        patch.status = Sparse;
        return patch;
    }
    patch.invWeight = 1.f / w;
    patch.support = w*w / w2;
    if (!(patch.support >= 4.f)) {
        patch.status = LowSupport;
        return patch;
    }
    // Entries involving the constant basis contain height moments only.
    const float mu = system.entry(1,0) / w, mv = system.entry(2,0) / w;
    const float xx = 2.f*system.entry(3,0) / w - mu*mu;
    const float xy = system.entry(4,0) / w - mu*mv;
    const float yy = 2.f*system.entry(5,0) / w - mv*mv;
    const float gap = sycl::sqrt((xx-yy)*(xx-yy) + 4.f*xy*xy);
    const float largest = xx + yy + gap;
    if (!(largest > 0.f && xx + yy - gap >= 0.05f*largest)) {
        patch.status = Collinear;
        return patch;
    }
    patch.status = system.solve(patch.theta) ? Valid : IllConditioned;
    return patch;
}

// Envelope derivative of exactly the fitted objective. d theta cancels
// at the minimum. The caller handles weights, the factor two and 1/N.
inline float residuals(const float* t, const Member& s, float eta, float3& gx, float3& gm) {
    const float u = s.x.x(), v = s.x.y();
    const float qu = t[1] + t[3]*u + t[4]*v;
    const float qv = t[2] + t[4]*u + t[5]*v;
    const float q = t[0] + 0.5f*(u*(t[1]+qu) + v*(t[2]+qv));
    const float rp = s.x.z() - q;
    const float ru = s.m.x() + s.m.z()*qu;
    const float rv = s.m.y() + s.m.z()*qv;
    gx = float3{-rp*qu + eta*s.m.z()*(ru*t[3] + rv*t[4]),
                -rp*qv + eta*s.m.z()*(ru*t[4] + rv*t[5]), rp};
    gm = eta * float3{ru, rv, ru*qu + rv*qv};
    return rp*rp + eta*(ru*ru + rv*rv);
}

} // namespace Pale::Mls
