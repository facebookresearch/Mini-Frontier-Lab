#include <bits/stdc++.h>
using namespace std;using I=long long;using Row=array<I,3>;
/*__POLICY__*/
int main(){
 ios::sync_with_stdio(false);cin.tie(nullptr);
 int n,k;cin>>n>>k;int sz=1;while(sz<n)sz*=2;
 vector<optional<S>> a(2*sz);
 for(int i=0;i<n;i++){Row r;cin>>r[0]>>r[1]>>r[2];a[sz+i]=single(r);}
 auto combine=[](const optional<S>&x,const optional<S>&y)->optional<S>{if(!x)return y;if(!y)return x;return join(*x,*y);};
 for(int i=sz-1;i>0;i--)a[i]=combine(a[i*2],a[i*2+1]);
 while(k--){int l,r;cin>>l>>r;optional<S>x,y;for(l+=sz,r+=sz;l<r;l/=2,r/=2){if(l%2)x=combine(x,a[l++]);if(r%2)y=combine(a[--r],y);}
 auto z=combine(x,y);string ans=answer(z?&*z:nullptr);
 for(unsigned char c:ans){static const char*h="0123456789abcdef";cout<<h[c>>4]<<h[c&15];}cout<<'\n';}
}
