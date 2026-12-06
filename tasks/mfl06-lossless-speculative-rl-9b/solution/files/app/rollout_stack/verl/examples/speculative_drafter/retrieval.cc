// For every anchor, retrieve the eight earlier occurrences with the longest
// matching suffix (ties: most recent). Features look only at the committed prefix.
#include <array>
#include <cstdint>
#include <unordered_map>

struct Ends {
    int32_t recent[8]{};
    int n = 0, cursor = 0;
    void insert(int t) { recent[cursor++ & 7] = t; if(n<8) ++n; }
};
extern "C" void retrieve(const int32_t *tok, int len, const int32_t *anchors, int na,
                         int32_t *ends, int32_t *matched) {
    std::array<std::unordered_map<uint64_t, Ends>,8> seen;
    int a = 0;
    for(int t=0; t<len && a<na; ++t) {
        uint64_t hashes[8], h=14695981039346656037ULL;
        int n = t<7?t+1:8;
        for(int k=0;k<n;++k) {
            h = (h ^ (tok[t-k]+1)) * 1099511628211ULL;
            hashes[k]=h;
        }
        if(t==anchors[a]+1) {
            int count=0;
            for(int k=n-1;k>=0 && count<8;--k) {
                auto it=seen[k].find(hashes[k]);
                if(it==seen[k].end()) continue;
                const Ends& s=it->second;
                for(int j=1;j<=s.n && count<8;++j) {
                    int u=s.recent[(s.cursor-j)&7]; bool dup=false;
                    for(int i=0;i<count;++i) if(ends[a*8+i]==u) dup=true;
                    if(!dup) { ends[a*8+count]=u; matched[a*8+count]=k+1; ++count; }
                }
            }
            for(;count<8;++count) {ends[a*8+count]=-1;matched[a*8+count]=0;}
            ++a;
        }
        for(int k=0;k<n;++k) seen[k][hashes[k]].insert(t);
    }
}

// Look up the suffix again after each of the teacher-forced draft tokens.
// Only an occurrence with an observed successor at the root is eligible.
extern "C" void dynamic_retrieve(const int32_t *tok, int len, const int32_t *anchors, int na,
                                 int depth, int16_t *distance, uint8_t *matched) {
    struct History { int recent[20]{}; int n=0, cursor=0;
        void insert(int t){recent[cursor++%20]=t;if(n<20)++n;} };
    std::array<std::unordered_map<uint64_t,History>,8> seen;
    int first=0;
    for(int t=0;t<len;++t) {
        uint64_t hashes[8],h=14695981039346656037ULL;
        int n=t<7?t+1:8;
        for(int k=0;k<n;++k){h=(h^(tok[t-k]+1))*1099511628211ULL;hashes[k]=h;}
        while(first<na && anchors[first]+depth<t)++first;
        if(first==na)break;
        for(int a=first;a<na && anchors[a]+1<=t;++a){
            int d=t-anchors[a]-1;int off=(a*depth+d)*8; int count=0;
            for(int k=n-1;k>=0 && count<8;--k){
                auto it=seen[k].find(hashes[k]);if(it==seen[k].end())continue;
                const History& s=it->second;
                for(int j=1;j<=s.n && count<8;++j){
                    int u=s.recent[(s.cursor-j)%20];if(u>anchors[a])continue;
                    bool dup=false;for(int i=0;i<count;++i)if(distance[off+i]==t-u)dup=true;
                    if(!dup){distance[off+count]=int16_t(t-u);matched[off+count]=uint8_t(k+1);++count;}
                }
            }
            for(;count<8;++count){distance[off+count]=0;matched[off+count]=0;}
        }
        for(int k=0;k<n;++k)seen[k][hashes[k]].insert(t);
    }
}
