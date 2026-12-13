// Dawn pass. A deterministic 3D orbital shot, in units of frame height.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cassert>
#include <random>
#include <vector>
#include <thread>
#include <string>
using namespace std;
constexpr float PI=3.14159265f, TAU=2*PI;
int W=1920,H=1080;
struct V {
    float x=0,y=0,z=0;
    V operator+(V b) const {return {x+b.x,y+b.y,z+b.z};}
    V operator-(V b) const {return {x-b.x,y-b.y,z-b.z};}
    V operator-() const {return {-x,-y,-z};}
    V operator*(float f) const {return {x*f,y*f,z*f};}
    V operator/(float f) const {return *this*(1/f);}
    V& operator+=(V b){return *this=*this+b;}
    V mul(V b) const {return {x*b.x,y*b.y,z*b.z};}
};
float dot(V a,V b){return a.x*b.x+a.y*b.y+a.z*b.z;}
V cross(V a,V b){return {a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x};}
float len(V a){return sqrtf(dot(a,a));}
V norm(V a){return a/max(.000001f,len(a));}
float sat(float v){return min(1.f,max(0.f,v));}
float smooth(float a,float b,float x){float v=sat((x-a)/(b-a));return v*v*(3-2*v);}
template<class T>T mix(T a,T b,float k){return a+(b-a)*k;}
float sq(float a){return a*a;}
float gauss(float x){return expf(-x*x);}
float frac(float x){return x-floorf(x);}
uint32_t hash32(uint32_t x){x^=x>>16; x*=0x7feb352du; x^=x>>15; x*=0x846ca68bu; return x^(x>>16);}
float noise(int a,int b){return float(hash32(uint32_t(a)*7133u+uint32_t(b)*858293u)>>8)/16777216;}
float noise2(float x,float y){
    int i=floorf(x),j=floorf(y);float u=frac(x),v=frac(y);
    return mix(mix(noise(i,j),noise(i+1,j),u),mix(noise(i,j+1),noise(i+1,j+1),u),v);
}
template<class F> void parallelRows(int n,F task){
    const int nt=8;
    array<thread,nt> threads;
    for(int k=0;k<nt;k++)threads[k]=thread([&,k]{for(int j=k;j<n;j+=nt)task(j);});
    for(auto& t:threads)t.join();
}
struct Tex{
    int w,h; vector<uint8_t> v;
    Tex(string name){
        FILE* f=fopen(("maps/"+name).c_str(),"rb");assert(f);
        fread(&w,4,1,f);fread(&h,4,1,f);v.resize(w*h);auto n=fread(v.data(),1,w*h,f);assert(n==v.size());fclose(f);
    }
    float at(float u,float t) const {
        float x=clamp(u*w-.5f,0.f,float(w-2)), y=clamp(t*h-.5f,0.f,float(h-2));
        int i=int(x),j=int(y);const uint8_t* a=v.data()+j*w+i;
        return mix(mix<float>(a[0],a[1],x-i),mix<float>(a[w],a[w+1],x-i),y-j)/255.f;
    }
};
Tex terrain("terrain"),cloud("clouds"),night("lights"),coast("coast"),coastGlow("coast-bloom"),nightGlow("lights-bloom"),dust("dust"),mistTex("mist");
vector<V> pixels;
struct Camera{
    float angle,dx,dy,R,cx,cy,sunA,sx,sy,sun,lon,sl,cl,rollC,rollS;
    Camera(float a):angle(a){
        dx=.004f*sinf(a);dy=.004f*cosf(a);
        R=1.145f+.015f*sinf(a-.4f);
        cx=.226f+.022f*sinf(a);cy=1.547f+.017f*cosf(a);
        sunA=.544f+.041f*cosf(a+.1f);
        sun=.86f+.32f*sinf(a-.72f);
        sx=cx+sinf(sunA)*(R-.006f+.008f*sinf(a-.72f));sy=cy-cosf(sunA)*(R-.006f+.008f*sinf(a-.72f));
        lon=(108.f+3.4f*sinf(a))*PI/180;
        float lat=(3+1.6f*cosf(a))*PI/180;
        sl=sinf(lat);cl=cosf(lat);
        float roll=(-12.f+1.9f*sinf(a+.4f))*PI/180;rollC=cosf(roll);rollS=sinf(roll);
    }
};
V atmosphere(float x,float y,const Camera& cam){
    float px=x-cam.cx,py=cam.cy-y;
    float rad=sqrtf(px*px+py*py),alt=rad-cam.R;
    float ex=x-cam.sx, ey=y-cam.sy,sd=sqrtf(ex*ex+ey*ey);
    float glow=gauss(sd/.47f);
    V c;
    if(alt>=0){
        float d=dust.at((x+.08f+cam.dx)*.5f,y*.89f+.045f+cam.dy);
        c=V{2.1,5.6,13.2}+V{8,25,54}*gauss((alt-.02f)/.41f);
        c+=V{70,95,164}*d*(.29f+.84f*gauss((x-.61f)/.79f));
        c+=V{3,5,11}*gauss((y-.5f)/.5f);
        // Ozone, broad Rayleigh limb and the cold, narrow stratopause.
        c+=(V{12,48,115}*expf(-alt*24)+V{46,112,162}*expf(-alt*127)
              +V{54,75,92}*gauss((alt-.003f)*460))*(.50f+.86f*glow);
    }else{
        // Pinhole ray intersected with a unit sphere at 2.8 radii from the eye.
        float u=px/cam.R,v=py/cam.R,r2=u*u+v*v;
        float z=sqrtf(max(0.f,1-r2)),D=2.8f,F=sqrtf(D*D-1),k=F*(D-z)/(F*F+r2);
        float nx=(u*cam.rollC-v*cam.rollS)*k,ny=(u*cam.rollS+v*cam.rollC)*k,nz=D-F*k;
        float longi=frac(.5f+(cam.lon+atan2f(nx,nz*cam.cl-ny*cam.sl))/TAU);
        float lat=.5f-asinf(clamp(ny*cam.cl+nz*cam.sl,-1.f,1.f))/PI;
        float b=terrain.at(longi,lat),land=smooth(.038f,.112f,b);
        float ax=(longi-.75f)*4,ay=lat*2;
        float city=night.at(longi,lat),halo=nightGlow.at(longi,lat);
        if(ax>0&&ax<1&&ay>0&&ay<1){
            float w=sat(min({ax,1-ax,ay,1-ay})*44)*smooth(.025f,.24f,z);
            city=mix(city,coast.at(ax,ay),w); halo=mix(halo,coastGlow.at(ax,ay),w);
        }
        float cu=longi+.00089f*sinf(cam.angle-.2f),cv=lat+.0005f*cosf(cam.angle);
        // Soften the join between the two mosaicked weather bands.
        float blend=.34f+.43f*gauss((cv-.27f)/.08f);
        float m=mix(cloud.at(cu,cv),cloud.at(frac(cu+.21f),cv+.051f),blend);
        float tiny=mistTex.at(frac(2.6f*cu+.21f),cv*1.45f+.083f);
        float mass=mistTex.at(cu-.43f,cv+.165f);
        m=.54f*m+.46f*mass;
        float mist=sat((m-.03f)*1.12f+(.51f*tiny-.122f)*smooth(0,.24f,m));
        float bump=m-mix(cloud.at(cu+.00026f,cv-.00046f),cloud.at(frac(cu+.21026f),cv+.05054f),blend);
        float d=-alt;
        float daylight=expf(-d*(6.5f+6.f*(1-glow)))*(.17f+.83f*glow);
        float rim=expf(-d*11);
        float clouds=(mist*.84f+.42f*bump);
        V water=V{3,12,25}+V{3,9,16}*glow;
        V soil=V{4,9,18}+V{20,37,56}*b;
        c=mix(water,soil,land)+V{2,11,26}*rim;
        c+=V{47,66,87}*clouds*(.35f+.42f*glow+.2f*rim);
        c+=V{54,84,114}*daylight*(.48f+clouds*1.75f+(1-land)*.29f);
        float intensity=(.84f+.47f*noise(int(longi*45000),int(lat*22500)))*(1-.69f*mist)*smooth(.02f,.23f,z);
        c+=V{319,192,74}*(city*intensity)+V{161,79,31}*halo*(1.12f-.6f*mist);
        c+=V{12,37,74}*(expf(-d*14)*(.65f+.62f*glow));
        c+=(V{26,86,143}*expf(-d*70)+V{65,95,107}*expf(-d*410))*(.62f+glow*.62f);
    }
    // Sunlight refracted along the limb, with a warmer forward-scattering core.
    float air=gauss((alt-.0035f)/.021f)*gauss(sd/.27f);
    c+=V{61,79,112}*(air*cam.sun);
    c+=V{62,78,100}*(cam.sun*gauss(sd/.19f)*(.62f+.38f*smooth(-.04f,.04f,alt)));
    c+=V{221,128,40}*(gauss(sd/.059f)*cam.sun);
    c+=V{282,196,109}*(gauss(sd/.024f)*cam.sun);
    c+=V{545,493,348}*(gauss(sd/.011f)*cam.sun);
    return c;
}
void stars(const Camera& cam){
    mt19937 gen(741);
    auto rnd=[&](){return float(gen()>>8)/16777216.f;};
    for(int k=0;k<11800;k++){
        float x=rnd()*1.8f-.01f+cam.dx, y=rnd()*1.02f-.01f+cam.dy;
        float weight=rnd(),hue=rnd(),w=rnd()*TAU;
        float d=hypotf(x-cam.cx,y-cam.cy)-cam.R;
        if(d<=0)continue;
        float intensity=9+190*powf(weight,15)+86*powf(weight,225);
        intensity*=(1+.2f*sinf(cam.angle*(k%4+1)+w))*smooth(.002,.063,d)*(.44f+.56f*gauss((x-.53f)/.74f));
        V rgb=mix(V{.48,.74,1},V{1,.92,.78},hue)*intensity;
        float sz=(.3f+.35f*weight+.50f*powf(weight,160))*H/1080;
        int n=weight>.978f?int(12*sz+1):int(2*sz+1);
        for(int j=max(0,int(y*H)-n);j<=min(H-1,int(y*H)+n);j++){
            for(int i=max(0,int(x*H)-n);i<=min(W-1,int(x*H)+n);i++){
                float xx=(i+.5f-x*H)/sz,yy=(j+.5f-y*H)/sz,f=xx*xx+yy*yy;
                float light=expf(-.83f*f);
                if(n>5) light+=.17f/(.99f+f*.23f)+.088f*gauss(xx/6)*gauss(yy/.54f);
                pixels[j*W+i]+=rgb*light;
            }
        }
    }
}
#include "orbits.h"
#include "craft.h"
// Sensor halation. Blur just the very bright areas at two spatial scales.
void bloom(){
    int w=W/4,h=H/4;
    vector<V> src(w*h),tmp(w*h),out(w*h);
    parallelRows(h,[&](int j){for(int i=0;i<w;i++){
        V sum;
        for(int y=0;y<4;y++)for(int x=0;x<4;x++){
            V s=pixels[(4*j+y)*W+4*i+x];
            sum+=s*(smooth(110,265,max({s.x,s.y,s.z}))/max(16.f,max({s.x,s.y,s.z})*.056f));
        }
        src[j*w+i]=sum;
    }});
    for(int r:{1,2,4,8}){
        parallelRows(h,[&](int j){
            V t;
            for(int i=-r;i<=r;i++)t+=src[j*w+max(i,0)];
            for(int i=0;i<w;i++){
                tmp[j*w+i]=t/(2*r+1);
                t+=src[j*w+min(w-1,i+r+1)]-src[j*w+max(0,i-r)];
            }
        });
        parallelRows(w,[&](int i){
            V t;
            for(int j=-r;j<=r;j++)t+=tmp[w*max(0,j)+i];
            for(int j=0;j<h;j++){
                src[j*w+i]=t/(2*r+1);out[j*w+i]+=src[j*w+i]*(r==1?.116f:.053f);
                t+=tmp[min(h-1,j+r+1)*w+i]-tmp[max(0,j-r)*w+i];
            }
        });
    }
    parallelRows(H,[&](int j){for(int i=0;i<W;i++){
        float x=clamp(.25f*i-.375f,0.f,float(w-2)),y=clamp(.25f*j-.375f,0.f,float(h-2));
        int a=int(y)*w+int(x);
        pixels[j*W+i]+=mix(mix(out[a],out[a+1],frac(x)),mix(out[a+w],out[a+w+1],frac(x)),frac(y));
    }});
}
uint8_t limit(float f){
    if(f>218)f=255.f-37.f*expf((218-f)/37);
    return (uint8_t)clamp(f+.5f,0.f,255.f);
}
void film(int fr,int count,bool atlas){
    Camera cam(fr*TAU/count);
    if(atlas) {
        // Square background for the explanatory station diagram. Its SVG is
        // in screen coordinates, not latitude / longitude or a simulation.
        cam.R=.518f;cam.cx=.455f;cam.cy=1.006f;
        cam.lon=112.f*PI/180;cam.sl=.055f;cam.cl=sqrtf(1-cam.sl*cam.sl);
        cam.sun=.38f;cam.sx=cam.cx+.33f;cam.sy=cam.cy-.392f;
    }
    parallelRows(H,[&](int j){
        for(int i=0;i<W;i++)pixels[j*W+i]=atmosphere((i+.5f)/H,(j+.5f)/H,cam);
    });
    stars(cam);
    if(!atlas){paths(cam);craft(cam);}
    bloom();
    vector<uint8_t> out(W*H*3);
    parallelRows(H,[&](int j){
        for(int i=0;i<W;i++){
            int idx=j*W+i;float x=(i+.5f)/H,y=(j+.5f)/H;
            V p=pixels[idx];
            float dx=x-cam.sx,dy=y-cam.sy;
            float ray=gauss(dy/.0011f)*gauss(dx/.34f)+.35f*gauss(dy/.0039f)*gauss(dx/.47f);
            float star=.85f*gauss((dy+.72f*dx)*1600)*gauss(dx*13)+gauss((dy-1.42f*dx)*1300)*gauss(dx*20);
            p+=V{86,87,86}*((ray+star)*cam.sun);
            float gate=1-.29f*sat(.79f*sq(x-.8f)+1.85f*sq(y-.46f));
            float grain=(noise(i,j)-.5f)*2.1f;
            out[3*idx]=limit(p.x*gate+grain);
            out[3*idx+1]=limit(p.y*gate+grain);
            out[3*idx+2]=limit(p.z*gate+grain);
        }
    });
    fwrite(out.data(),1,out.size(),stdout);
}
int main(int argc,char**argv){
    if(argc==2 && string(argv[1])=="diagram"){
        W=H=1600;pixels.resize(W*H);film(0,1,true);return 0;
    }
    if(argc!=5){fprintf(stderr,"usage: orbit height period start frames | orbit diagram\n");return 2;}
    H=atoi(argv[1]);W=H*16/9;pixels.resize(W*H);
    for(int i=0;i<atoi(argv[4]);i++){
        if(i%30==0)fprintf(stderr,"frame %d\n",i);
        film(i+atoi(argv[3]),atoi(argv[2]),false);
    }
}
