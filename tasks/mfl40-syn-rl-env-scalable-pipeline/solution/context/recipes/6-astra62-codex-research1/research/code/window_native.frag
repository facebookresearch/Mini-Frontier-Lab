#include <bits/stdc++.h>
#include <sqlite3ext.h>
SQLITE_EXTENSION_INIT1
using namespace std;
using I=long long;
using Row=array<I,3>;
/*__POLICY__*/
struct Queue {
#ifdef COUNTERFACTUAL_RESCAN
    deque<Row> all;
    void push(Row a) {all.push_back(a);}
    void pop() {if(all.empty()) throw runtime_error("empty queue");all.pop_front();}
    string get() {
        optional<S> x;
        for(auto &r:all){auto v=single(r);x=x?optional<S>(join(*x,v)):optional<S>(move(v));}
        return answer(x?&*x:nullptr);
    }
#else
    struct Entry{Row r; S ag;};
    vector<Entry> front,back;
    void push(Row a){S x=single(a);if(!back.empty()) x=join(back.back().ag,x);back.push_back({a,move(x)});}
    void pop(){
        if(front.empty())while(!back.empty()){
            Row a=back.back().r;back.pop_back();S x=single(a);
            if(!front.empty())x=join(x,front.back().ag);
            front.push_back({a,move(x)});
        }
        if(front.empty())throw runtime_error("empty queue");
        front.pop_back();
    }
    string get() {
        if(front.empty())return answer(back.empty()?nullptr:&back.back().ag);
        if(back.empty())return answer(&front.back().ag);
        S x=join(front.back().ag,back.back().ag);return answer(&x);
    }
#endif
};
static Queue*& state(sqlite3_context* c){
    void* p=sqlite3_aggregate_context(c,sizeof(Queue*));if(!p)throw bad_alloc();
    return *static_cast<Queue**>(p);
}
static void st(sqlite3_context*c,int n,sqlite3_value** v){
    try{Queue*& q=state(c);if(!q)q=new Queue;
        Row row{sqlite3_value_int64(v[0]),sqlite3_value_int64(v[1]),sqlite3_value_int64(v[2])};q->push(row);}
    catch(const exception&e){sqlite3_result_error(c,e.what(),-1);}
}
static void inv(sqlite3_context*c,int n,sqlite3_value**v){
    try{Queue*& q=state(c);if(!q)throw runtime_error("empty inverse");q->pop();}
    catch(const exception&e){sqlite3_result_error(c,e.what(),-1);}
}
static void value(sqlite3_context*c){
    try{Queue*& q=state(c);string z=q?q->get():answer(nullptr);
#ifdef STAT_TEXT
    sqlite3_result_text(c,z.data(),(int)z.size(),SQLITE_TRANSIENT);
#else
    sqlite3_result_int64(c,stoll(z));
#endif
    }catch(const exception&e){sqlite3_result_error(c,e.what(),-1);}
}
static void fin(sqlite3_context*c){value(c);try{Queue*&q=state(c);delete q;q=nullptr;}catch(...){}}
extern "C" int sqlite3_extension_init(sqlite3* db,char**error,const sqlite3_api_routines* api){
    SQLITE_EXTENSION_INIT2(api);
    return sqlite3_create_window_function(db,"frame_stat",3,SQLITE_UTF8|SQLITE_DETERMINISTIC,nullptr,st,fin,value,inv,nullptr);
}
