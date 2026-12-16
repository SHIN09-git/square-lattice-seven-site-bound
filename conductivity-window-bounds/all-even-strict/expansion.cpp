// Exact finite inequality for the two-adic expansion, THEOREM.md section 2.
// Build with: c++ -O2 -std=c++17 expansion.cpp -o expansion
#include <algorithm>
#include <array>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {
int count_bits(int mask) {
    int n = 0;
    while (mask) { mask &= mask-1; ++n; }
    return n;
}

struct Check {
    const int m;
    const int full;
    std::vector<int> weak;
    std::array<int,12> a{};
    int p = 0, q = 0;
    std::array<std::array<int,4>,12> near{};
    std::array<int,12> plus{}, minus{};
    int upper1 = 0, upper2 = 0;
    int masks = 0, second = 0;
    std::int64_t points = 0;

    Check(int m_, std::vector<int> w) : m(m_), full((1<<m)-1), weak(w) {
        if (m>12 || (weak.size()!=2 && weak.size()!=4))
            throw std::runtime_error("bad size");
        for (int j=0; j<m; ++j) {
            for (unsigned k=0; k<weak.size(); ++k)
                near[j][k]=(j-weak[k]+m)%m;
            plus[j]=(j+2)%m;
            minus[j]=(j-2+m)%m;
        }
    }

    int shift(int x, int k) const {
        k = (k+m)%m;
        return ((x<<k)&full) | (x>>(m-k));
    }

    // For each rounded left-hand vector, take the largest legal right
    // coordinate independently. Both linear objectives are increasing.
    void leaf(int left) {
        int right = 0;
        for (int j=0; j<m; ++j) {
            bool high = q & (1<<j);
            int v = high ? 10 : 2;
            int w = std::max(a[near[j][0]],a[near[j][1]]);
            if (weak.size()==4) w = std::max(w,std::max(a[near[j][2]],a[near[j][3]]));
            v = std::min(v,10-w);
            int u = std::max(a[plus[j]],a[minus[j]]);
            if (u>=5) v = 0;
            else if (u==2) v = std::min(v,2);
            if (high && v<2) return;   // no compatible right-hand vector
            right += v;
        }
        ++points;
        upper1 = std::max(upper1, left+right);
        upper2 = std::max(upper2, 2*left+right);
    }

    void visit(int i, int left) {
        if (i==m) { leaf(left); return; }
        int bottom = (p & (1<<i)) ? 2 : 0;
        int top = bottom ? 10 : 2;
        // A weakly adjacent high right coordinate is at least two.
        for (int d: weak) if (q & (1<<((i+d+m)%m))) top = std::min(top,8);
        for (int value: {0,2,5,8,10}) {
            if (bottom<=value && value<=top) {
                a[i] = value;
                visit(i+1, left+value);
            }
        }
    }

    void run() {
        for (p=1; p<=full; ++p) {
            // Use only simultaneous translation of the labels on both sides.
            bool representative = true;
            for (int k=1; k<m; ++k)
                if (shift(p,k)<p) representative = false;
            if (!representative) continue;
            int allowed = full ^ (shift(p,2) | shift(p,-2));
            for (q=allowed; q; q=(q-1)&allowed) {
                if (count_bits(p)>count_bits(q)) continue;
                ++masks;
                upper1=upper2=0;
                visit(0,0);
                if (3*upper1<=20*m) continue;
                ++second;
                if (upper2>9*m)
                    throw std::runtime_error("unproved mask pair");
            }
        }
        if (!masks || !points) throw std::runtime_error("empty enumeration");
        std::cout << "m=" << m << ", weak:";
        for (int d: weak) std::cout << ' ' << d;
        std::cout << ", mask pairs=" << masks << ", second bound=" << second
                  << ", left vectors=" << points << '\n';
    }
};
}

int main() {
    Check(4, {1,-1}).run();
    Check(12, {3,-3}).run();
    Check(12, {1,-1,5,-5}).run();
    std::cout << "PASS: both alternative upper bounds cover all mask pairs.\n";
}
