// A dimensionless, isothermal 2D experiment. All arithmetic is double.
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
#include <omp.h>
using namespace std;
using Clock = chrono::steady_clock;
double seconds(Clock::time_point start) {
    return chrono::duration<double>(Clock::now() - start).count();
}

struct Config {
    int n, steps, ramp, stride, gap;
    double speed, tau, width;
    double radius() const { return n/2.0 - 1; }
    double tip() const { return radius() - gap; }
    int fields() const { return n*n*3; }
    int size() const { return steps*2 + steps/stride*fields(); }
};

constexpr int dx[] = {0,1,0,-1,0,1,-1,-1,1};
constexpr int dy[] = {0,0,1,0,-1,1,1,-1,-1};
constexpr int opposite[] = {0,3,4,1,2,7,8,5,6};
constexpr double weight[] = {4./9,1./9,1./9,1./9,1./9,1./36,1./36,1./36,1./36};

template<class T> using Cell = array<T,9>;
struct Site {
    int index;
    double x,y;
    array<int,9> destinations;
    bool interior;
};

// Precompute streaming links. A link hitting the cup bounces back at its source.
vector<Site> geometry(const Config& c) {
    vector<Site> sites;
    auto fluid = [&](double x, double y){return x*x+y*y < c.radius()*c.radius();};
    for(int j=0;j<c.n;j++) for(int i=0;i<c.n;i++) {
        double x=i+0.5-c.n/2., y=j+0.5-c.n/2.;
        if(!fluid(x,y)) continue;
        Site s{i+j*c.n,x,y,{},true};
        for(int q=0;q<9;q++) {
            bool inside=fluid(x+dx[q],y+dy[q]);
            s.interior &= inside;
            s.destinations[q] = inside
                ? (s.index+dx[q]+dy[q]*c.n)*9+q : s.index*9+opposite[q];
        }
        sites.push_back(s);
    }
    return sites;
}

template<class T> struct State {
    int step=0;
    vector<Cell<T>> f;
    explicit State(const Config& c):f(c.n*c.n) {
        for(auto& a:f) copy_n(weight,9,a.begin());
    }
    // Absolute step determines the prescribed rotation, including the ramp.
    template<class Stream> void save(Stream& out) const {
        out.write((const char*)&step,sizeof step);
        out.write((const char*)f.data(),f.size()*sizeof(Cell<T>));
    }
    void load(ifstream& in) {
        in.read((char*)&step,sizeof step);
        in.read((char*)f.data(),f.size()*sizeof(Cell<T>));
        if(in.peek()!=EOF) throw runtime_error("checkpoint size");
    }
};

using Data = vector<double>;
void save_data(string path, const Data& data) {
    ofstream out(path,ios::binary);
    out.exceptions(ios::failbit|ios::badbit);
    out.write((const char*)data.data(),data.size()*sizeof(double));
    out.close();
}

template<class T, bool fused, bool bulk=false> struct Solver {
    Config c;
    const vector<Site>& sites;
    State<T> state;
    vector<Cell<T>> next,post;
    Solver(Config c,const vector<Site>& sites):c(c),sites(sites),state(c),
        next(c.n*c.n),post(fused?0:c.n*c.n) {}

    void stream(const Site& s, const Cell<T>& a) {
        if constexpr(bulk) {
            if(s.interior) {
                for(int q=0;q<9;q++) next[s.index+dx[q]+dy[q]*c.n][q]=a[q];
                return;
            }
        }
        for(int q=0;q<9;q++) {
            int d=s.destinations[q];
            next[d/9][d%9]=a[q];
        }
    }

    void advance(double* diagnostics, double* field) {
        int t=++state.step;
        double rate=c.speed/c.tip();
        double omega=rate*min(1.,double(t)/c.ramp);
        double theta=rate*(t<=c.ramp ? t*(t+1.)/(2*c.ramp) : t-(c.ramp-1.)/2);
        double cs=cos(theta), sn=sin(theta), mass=0, torque=0;
        for(const auto& s:sites) {
            const auto& a=state.f[s.index];
            double rho=0, px=0, py=0;
            for(int q=0;q<9;q++) {
                rho+=a[q]; px+=dx[q]*double(a[q]); py+=dy[q]*double(a[q]);
            }
            if(!(rho>0 && rho<2)) throw runtime_error("invalid density");
            mass+=rho;
            double u=px/rho, v=py/rho;
            // Penalize slip inside a two-ended rotating paddle, smoothing its edge.
            double along=abs(cs*s.x+sn*s.y), across=abs(cs*s.y-sn*s.x);
            double cover=clamp(min(c.tip()-along,c.width/2-across)+0.5,0.,1.);
            double du=0.45*cover*(-omega*s.y-u), dv=0.45*cover*(omega*s.x-v);
            torque+=rho*(s.x*dv-s.y*du);
            u+=du; v+=dv;
            if(field) {
                double* p=field+3*s.index;
                p[0]=rho; p[1]=u; p[2]=v;
            }
            // Shift the equilibrium so the collision transfers exactly rho * (du,dv).
            u+=(c.tau-1)*du; v+=(c.tau-1)*dv;
            double h=1-1.5*(u*u+v*v);
            Cell<T> out;
            for(int q=0;q<9;q++) {
                double cu=dx[q]*u+dy[q]*v;
                double eq=weight[q]*rho*(h+3*cu+4.5*cu*cu);
                out[q]=a[q]+(eq-a[q])/c.tau;
            }
            if constexpr(fused) stream(s,out);
            else post[s.index]=out;
        }
        if constexpr(!fused) for(const auto& s:sites) stream(s,post[s.index]);
        state.f.swap(next);
        diagnostics[0]=mass; diagnostics[1]=torque;
    }

    void run(int count, Data& data, ofstream* trace=nullptr) {
        for(int i=0;i<count;i++) {
            int step=state.step+1;
            auto field=step%c.stride ? nullptr : data.data()+2*count+i/c.stride*c.fields();
            advance(data.data()+2*i,field);
            if(trace) state.save(*trace);
        }
    }
};

// W02 only. Exact starts are prepared outside timing and never used by the predictor.
template<class T,bool fused,bool bulk=false>
void windows(Config c,const vector<Site>& sites,int workers,int trials) {
    using Engine=Solver<T,fused,bulk>;
    const int length=100;
    Engine reference(c,sites);
    omp_set_dynamic(0);
    omp_set_num_threads(workers);
    cout<<"phase,n,trial,sweeps,serial_s,batch_s\n";
    for(string phase:{"startup","steady"}) {
        vector<State<T>> starts;
        vector<Data> target(16,Data(2*length+length/c.stride*c.fields()));
        for(int j=0;j<16;j++) {
            starts.push_back(reference.state);
            reference.run(length,target[j]);
        }
        for(int n:{1,4,8,16}) for(int trial=0;trial<trials;trial++) {
            Engine serial(c,sites);
            serial.state=starts[0];
            vector<Data> output(n,Data(target[0].size()));
            auto start=Clock::now();
            for(auto& d:output) serial.run(length,d);
            double elapsed=seconds(start);
            for(int k=1;k<=3;k++) {
                vector<Engine> pool;
                for(int j=0;j<n*k;j++) {
                    pool.emplace_back(c,sites);
                    pool.back().state=starts[j%n];
                }
                vector<Data> results(n*k,Data(target[0].size()));
                start=Clock::now();
                for(int sweep=0;sweep<k;sweep++) {
                    #pragma omp parallel for schedule(static) if(n>1)
                    for(int j=0;j<n;j++) pool[sweep*n+j].run(length,results[sweep*n+j]);
                }
                double batch=seconds(start);
                for(int j=0;j<n*k;j++) {
                    const auto& end=(j%n==15) ? reference.state : starts[j%n+1];
                    auto& actual=pool[j].state;
                    if(results[j]!=target[j%n] || output[j%n]!=target[j%n] ||
                       actual.step!=end.step || actual.f!=end.f)
                        throw runtime_error("window replay mismatch");
                }
                cout<<phase<<','<<n<<','<<trial<<','<<k<<','<<elapsed<<','<<batch<<'\n';
            }
        }
    }
}

// Independent least-squares fit for each saved scalar versus scraper width.
void train(Config c,const vector<Site>& sites,const vector<double>& widths,string path) {
    double mean=0;
    for(double w:widths) mean+=w/widths.size();
    Data model(2*c.size());
    double variance=0;
    for(double w:widths) {
        c.width=w;
        Data d(c.size());
        Solver<double,true>(c,sites).run(c.steps,d);
        variance+=(w-mean)*(w-mean);
        for(int i=0;i<c.size();i++) {
            model[i]+=d[i]/widths.size();
            model[i+c.size()]+=(w-mean)*d[i];
        }
    }
    if(!(variance>0)) throw runtime_error("training widths");
    for(int i=0;i<c.size();i++) {
        model[i+c.size()]/=variance;
        model[i]-=mean*model[i+c.size()];
    }
    save_data(path,model);
}

template<class T,bool fused,bool bulk=false>
void execute(Config c,string mode,string path,string asset,int workers,int trials,
             vector<double> widths) {
    auto start=Clock::now();
    auto sites=geometry(c);
    if(mode=="windows") return windows<T,fused,bulk>(c,sites,workers,trials);
    Data output(c.size());
    if(mode=="fit" || mode=="predict") {
        if(mode=="fit") train(c,sites,widths,asset);
        ifstream in(asset,ios::binary);
        in.exceptions(ios::failbit|ios::badbit);
        Data model(2*c.size());
        in.read((char*)model.data(),model.size()*sizeof(double));
        for(int i=0;i<c.size();i++) output[i]=model[i]+c.width*model[i+c.size()];
    } else {
        Solver<T,fused,bulk> solver(c,sites);
        if(mode=="resume") {
            ifstream in(asset,ios::binary);
            in.exceptions(ios::failbit|ios::badbit);
            solver.state.load(in);
            if(solver.state.step!=c.steps-100) throw runtime_error("checkpoint step");
        } else if(mode=="trace") {
            solver.run(c.steps-100,output);
            ofstream checkpoint(asset,ios::binary);
            checkpoint.exceptions(ios::failbit|ios::badbit);
            solver.state.save(checkpoint);
            checkpoint.close();
        } else if(mode!="run") throw runtime_error("unknown mode");
        if(mode!="run") {
            ofstream trace(path+".states",ios::binary);
            trace.exceptions(ios::failbit|ios::badbit);
            output.assign(200+100/c.stride*c.fields(),0.);
            solver.run(100,output,&trace);
            trace.close();
        } else solver.run(c.steps,output);
    }
    for(double x:output) if(!isfinite(x)) throw runtime_error("nonfinite output");
    save_data(path,output);
    cout.precision(12);
    cout<<seconds(start)<<'\n';
}

int main(int argc,char** argv) try {
    if(argc<15) throw runtime_error("use mock/run.py");
    Config c{stoi(argv[1]),stoi(argv[2]),stoi(argv[3]),stoi(argv[4]),stoi(argv[5]),
             stod(argv[6]),stod(argv[7]),stod(argv[8])};
    string method=argv[9],mode=argv[10],path=argv[11],asset=argv[12];
    int workers=stoi(argv[13]),trials=stoi(argv[14]);
    vector<double> widths;
    for(int i=15;i<argc;i++) widths.push_back(stod(argv[i]));
    if(c.n<12 || c.n>256 || c.steps<100 || c.ramp<=0 || c.stride<=0 ||
       100%c.stride || c.steps%100 || c.tip()<=0 || c.tau<=0.5 ||
       (mode=="windows" && c.ramp!=1600)) throw runtime_error("invalid case");
    if(method=="B00") execute<double,false>(c,mode,path,asset,workers,trials,widths);
    else if(method=="K01" || method=="L08") execute<double,true>(c,mode,path,asset,workers,trials,widths);
    else if(method=="K03") execute<double,true,true>(c,mode,path,asset,workers,trials,widths);
    else if(method=="P01") execute<float,false>(c,mode,path,asset,workers,trials,widths);
    else if(method=="K08") execute<float,true>(c,mode,path,asset,workers,trials,widths);
    else throw runtime_error("unknown method");
} catch(const exception& e) {
    cerr<<e.what()<<'\n';
    return 1;
}
