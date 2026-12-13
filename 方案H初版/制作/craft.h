// Optical spacecraft. Mesh coordinates in metres, +Z is the optical axis.
// Small CPU rasterizer, subpixel visibility and procedural finishes.
namespace spacecraft {
constexpr V X{1,0,0},Y{0,1,0},Z{0,0,1};
V rot(V p,V axis,float rad){
    float c=cosf(rad),s=sinf(rad);
    return p*c+cross(axis,p)*s+axis*(dot(p,axis)*(1-c));
}
enum Finish { alloy, blanket, gold, dark, mirror, silicon, silver, lens, rim, goldPlate, insulator, mouth };
struct Vertex {V pos,normal,uv;};
struct Triangle { Vertex p,q,r; Finish kind;};
vector<Triangle> mesh;
void quad(V a,V b,V c,V d,V n,V m,Finish k){
    Vertex v0={a,n,{0,0,0}},v1={b,m,{1,0,0}},v2={c,m,{1,1,0}},v3={d,n,{0,1,0}};
    mesh.push_back({v0,v1,v2,k});mesh.push_back({v0,v2,v3,k});
}
void rect(V p,V u,V v, Finish k){
    V n=norm(cross(u,v));
    quad(p-u-v,p+u-v,p+u+v,p-u+v,n,n,k);
}
void box(V p,V u,V v,V w,Finish k){
    for(float a:{-1.f,1.f}){
        rect(p+w*a,u*a,v,k);rect(p+u*a,v*a,w,k);rect(p+v*a,w*a,u,k);
    }
}
void block(V p,float l,float w,float h,Finish k){box(p,X*(l/2),Y*(w/2),Z*(h/2),k);}
void tube(V a,V b,float r,float s,Finish k,int sides=32,bool caps=true){
    V axis=norm(b-a),u=norm(cross(axis,abs(axis.z)>.94f?Y:Z)),v=cross(axis,u);
    V prev=u;
    for(int i=1;i<=sides;i++){
        float f=i*TAU/sides; V cur=u*cosf(f)+v*sinf(f);
        V na=norm(prev+axis*((r-s)/len(b-a))),nb=norm(cur+axis*((r-s)/len(b-a)));
        if(sides<18)na=nb=norm(na+nb);
        quad(a+prev*r,a+cur*r,b+cur*s,b+prev*s,na,nb,k);
        if(caps){
            mesh.push_back({{b,axis,{}},{b+prev*s,axis,prev},{b+cur*s,axis,cur},k});
            mesh.push_back({{a,-axis,{}},{a+cur*r,-axis,cur},{a+prev*r,-axis,prev},k});
        }
        prev=cur;
    }
}
void rod(V a,V b,float r,Finish k,int m=8){tube(a,b,r,r,k,m);}
void ring(float base,float r,float depth,Finish k){tube(Z*base,Z*(base+depth),r,r,k,80);}
void body(){
    block({},1.44,1.52,1.36,alloy);
    block(Z*(-.675f),1.5,1.56,.108,goldPlate);
    block(Z*.667f,1.51,1.59,.131,insulator);
    block(Z*.75f,1.46,1.52,.04,gold);
    for(float a:{-1.f,1.f}){
        for(float b:{-1.f,1.f}){
            // Reflective insulation behind an aluminium perimeter frame.
            block({a*.735f,b*.76f,0},.06,.078,1.53,silver);
            block({a*.73f,0,b*.66f},.062,1.57,.051,silver);
            block({0,a*.768f,b*.667f},1.53,.04,.055,silver);
            block({a*.348f,b*.792f,-.04},.661,.04,1.14,gold);
            block({a*.72f,b*.39f,0},.08,.656,1.22,gold);
            block({a*.38f,.831f,b*.29f},.586,.043,.51,blanket);
            for(int j=0;j<7;j++){
                V o={a*.737f,b*.775f,-.60f+j*.195f};
                rod(o,o+Y*(b*.035f),.027,mirror);
            }
            // Fine struts tying the optics to the bus.
            rod({a*.648f,b*.68f,.78},{a*.428f,b*.425f,1.28},.022,alloy);
            rod({a*.655f,b*.689f,.78},{a*.38f,b*.405f,1.14},.013,dark);
            block({a*.672f,b*.668f,.785},.116,.124,.09,silver);
            rod({a*.67f,b*.67f,.83},{a*.67f,b*.67f,.872},.03,dark);
        }
        block({a*.776f,0,-.045},.043,1.34,.073,alloy);
        block({a*.784f,0,-.352},.04,1.47,.05,silver);
        block({a*.831f,.461,-.01},.088,.35,.47,insulator);
        for(int i=0;i<8;i++)block({a*.886f,.308f+i*.042f,-.013},.024,.016,.43,alloy);
        rod({a*.647f,.835,-.506},{a*.647f,.835,.603},.023,mirror);
        V feed={a*.595f,.74,-.625};
        rod(feed,feed+Y*.16f,.085,insulator);
        rod(feed+Y*.16f,feed+Y*.37f,.022,silver);
        tube(feed+Y*.37f,feed+Y*.416f,.078,.073,alloy,24);
        block({a*.44f,.38,-.805},.48,.65,.234,gold);
        rod({a*.619f,-.757,-.434},{a*.619f,-1.26,-.674},.012,alloy);
        for(int i=0;i<3;i++){
            float z=-.12f+.079f*i;
            V p={a*.27f,.869,z};
            for(int j=1;j<=20;j++){
                float b=j/20.f;
                V q={a*(.27f+.59f*sinf(b*PI*.52f)),.86f-.59f*(1-cosf(b*PI*.5f)),z+.18f*b};
                rod(p,q,.013,i==0?goldPlate:dark,5);p=q;
            }
        }
    }
    // Sun shade and sensor assembly, including nested baffles.
    ring(.75,.702,.089,alloy);ring(.84,.661,.086,dark);
    tube(Z*.915f,Z*1.205f,.641,.55,blanket,64);
    for(int i=0;i<8;i++)ring(.916f+i*.033f,.655f-i*.01f,.018,i%3==0?silver:insulator);
    ring(1.191,.59,.049,goldPlate);ring(1.24,.586,.10,mirror);
    ring(1.34,.607,.028,silver);ring(1.368,.591,.11,dark);
    for(int i=0;i<4;i++)ring(1.38f+i*.024f,.598,.01,mirror);
    ring(1.478,.602,.025,silver); ring(1.503,.572,.008,mouth);
    for(int i=0;i<8;i++)ring(1.514f+i*.001f,.521f-i*.021f,.0009,i%2?dark:insulator);
    ring(1.525,.37,.002,goldPlate);ring(1.528,.358,.003,dark);ring(1.531,.328,.004,lens);
    for(int i=0;i<28;i++){
        float f=TAU*i/28;V o={.58f*cosf(f),.58f*sinf(f),1.503f};
        rod(o,o+Z*.01f,.011,dark);
    }
    for(int i=0;i<12;i++){
        float f=TAU*i/12;V v={cosf(f),sinf(f),0};
        rod(v*.672f+Z*.92f,v*.582f+Z*1.193f,.02,alloy);
    }
    // Two radio heads and a small star tracker, with an independent optical axis.
    for(float a:{-.236f,.187f}){
        V p={a,.865,-.24};V q=norm(V{-.27,.77,.48});
        rod(p,p+q*.17f,.133,goldPlate,22);
        tube(p+q*.17f,p+q*.334f,.076,.144,alloy,28);
        rod(p+q*.335f,p+q*.35f,.131,dark,28);
    }
    V base={-.54,.793,.49};
    block(base,.204,.28,.2,dark);
    rod(base+Y*.18f,base+Y*.23f,.09,alloy,20);
    rod(base+Y*.23f,base+Y*.72f,.009,goldPlate);
}
void wings(float phase) {
    // Each solar wing turns on the axle, independently of the telescope.
    V v=rot(Y,X,-.08f+.19f*cosf(phase)),w=norm(cross(X,v));
    for(float side:{-1.f,1.f}){
        V u=X*side,p={0,0,-.154};
        auto axis=[&](float x,float z,float r,Finish f){rod(p+u*x,p+u*z,r,f,20);};
        axis(.74,.97,.244,alloy); axis(.97,1.09,.212,goldPlate);axis(1.09,1.485,.087,silver);
        for(int i=0;i<5;i++)axis(1.09f+i*.031f,1.106f+i*.031f,.119,insulator);
        for(float a:{-1.f,1.f}){
            rod(p+u*1.18f,p+u*1.57f+v*(a*.523f),.027,silver);
            rod(p+u*1.06f-v*.05f,p+u*1.525f+v*(a*.31f),.019,dark);
            rod(p+u*1.06f-v*.08f,p+u*1.525f+v*(a*.29f),.009,goldPlate);
        }
        for(int j=0;j<4;j++){
            V c=p+u*(2.052f+j*1.071f);
            box(c,X*.518f,v*.72f,w*.024f,alloy);
            rect(c+w*.025f,X*.497f,v*.699f,silicon);
            for(float b:{-1.f,1.f}){
                box(c+v*(b*.713f)+w*.025f,X*.515f,v*.008f,w*.014f,silver);
                box(c+u*(b*.51f)+w*.027f,X*.013f,v*.716f,w*.013f,goldPlate);
                for(float a:{-.55f,0.f,.55f})
                    box(c+u*(b*.53f)+v*a,X*.053f,v*.052f,w*.05f,mirror);
            }
        }
    }
}

struct Projected {V p,n,uv,world;};
const int AA=3;
int left,top,wd,ht;
struct Surface {float depth=-1e6f;V rgb;};
vector<Surface> screen;
V sun,shine;
float flash;
// Render the mesh again from the sun, then compare receiver depths.
constexpr int SH=1536;
vector<float> depth(SH*SH);
V su,sv;
V projectShadow(V p){
    return {SH*(.5f+.082f*dot(p,su)),SH*(.5f+.082f*dot(p,sv)),dot(p,sun)};
}
void shadow(V a,V b,V c){
    V ab=b-a,ac=c-a;float d=ab.x*ac.y-ac.x*ab.y;if(abs(d)<1e-5f)return;
    for(int j=max(0,int(min({a.y,b.y,c.y})));j<=min(SH-1,int(max({a.y,b.y,c.y})));j++)
        for(int i=max(0,int(min({a.x,b.x,c.x})));i<=min(SH-1,int(max({a.x,b.x,c.x})));i++){
            float v=((i+.5f-a.x)*ac.y-(j+.5f-a.y)*ac.x)/d,w=((j+.5f-a.y)*ab.x-(i+.5f-a.x)*ab.y)/d;
            if(v>=0&&w>=0&&v+w<1)depth[j*SH+i]=max(depth[j*SH+i],a.z+v*ab.z+w*ac.z);
        }
}
float shadowWeight(V pos){
    V t=projectShadow(pos);int i=int(t.x),j=int(t.y);
    if(i<=0||i>=SH-1||j<=0||j>=SH-1)return 1;
    return smooth(-.045f,-.009f,t.z-depth[j*SH+i]);
}
V shade(Finish kind,V n,V p,V uv,V position){
    float direct=shadowWeight(position);
    V base{75,90,110};float gloss=1,rough=25;
    float grain=noise(int(p.x*285),int(p.y*260));
    if(kind==gold||kind==blanket){
        // Wrinkled MLI is a high frequency normal map in local panel coordinates.
        float a=uv.x*41,b=uv.y*55;
        float g=noise2(a,b)+.56f*noise2(a/4,b/4);
        float h=noise2(a+12,b+3)+.58f*noise2(a/3,b/3);
        n=norm(n+V{g-.8f,h-.8f,.3f*grain}*1.15f);
        base=kind==gold?V{239,148,49}:V{185,196,210};gloss=2.2f;rough=20;
    }
    if(kind==silver){base={198,197,196};gloss=1.5f;rough=14;}
    if(kind==mirror){base={70,80,89};gloss=2.2f;rough=24;}
    if(kind==goldPlate){base={200,128,50};gloss=1.8f;rough=16;}
    if(kind==alloy){base={148,156,169};gloss=1.6f;}
    if(kind==insulator){base={46,53,64};gloss=.51f;}
    if(kind==dark){base={17,26,38};gloss=.3f;}
    if(kind==mouth)return {4,9,16};
    if(kind==lens){
        float r=len(uv);
        float sparkle=gauss(len(uv-V{-.33,.48,0})/.20f);
        return V{2,7,17}+V{4,20,48}*(r*r)+V{15,51,82}*gauss((r-.89f)*48)
           +V{75,125,94}*sparkle+V{10,29,100}*gauss(len(uv-V{.42,-.45,0})/.47f);
    }
    if(kind==silicon){
        float x=uv.x*10,y=uv.y*14;
        float l=abs(frac(x)-.5f),q=abs(frac(y)-.5f);
        float tint=noise(int(x),int(y));
        float wire=smooth(.437,.485,l)+smooth(.452,.49,q);
        float spec=gauss((p.x+.44f*p.y-shine.x)*.82f);
        V c=V{3,8,18}+V{4,9,13}*tint+V{14,38,77}*(spec*.92f+flash*.36f);
        c+=V{23,37,56}*(smooth(.20,.39,abs(frac(5*x)-.5f))*.34f);
        c+=V{67,108,144}*(.5f*wire+.36f*smooth(.826,.92,l+q));
        if(abs(uv.x-.5f)<.006||abs(uv.y-.5f)<.005)c+=V{47,63,79};
        return c+V{180,212,267}*direct*(gauss((p.x+.44f*p.y-shine.x)*4.6f)*flash);
    }
    V light=V{.028,.051,.094}+V{.16,.33,.52}*max(0.f,dot(n,norm(V{-.18,-.9,.26})));
    light+=V{.193,.256,.334}*max(0.f,dot(n,norm(V{-.55,.66,.23})));
    light+=V{1.14,1.14,1.07}*direct*max(0.f,dot(n,sun));
    V halfv=norm(sun+Z);
    float spec=powf(sat(dot(n,halfv)),rough);
    float env=powf(sat(dot(n,norm(V{-.55,.57,.6}))),rough*.65f);
    float fresnel=powf(1-sat(n.z),2);
    V refl=V{267,226,194}*direct*spec+V{52,76,108}*env+V{17,30,51}*fresnel;
    if(kind==gold||kind==goldPlate)refl=refl.mul({1,.72,.28});
    V lighted=base.mul(light)*(.90f+.14f*grain)+refl*gloss;
    V halfTone=V{.70,.82,.96};
    if(abs(position.x)>1.38 && abs(position.y)<4){
        lighted=lighted.mul(halfTone)*.59f+V{12,23,37};
    }
    return lighted;
}
void triangle(Projected a,Projected b,Projected c,Finish kind){
    V ab=b.p-a.p,ac=c.p-a.p;float d=ab.x*ac.y-ac.x*ab.y;if(d>=-1e-6f)return;
    int x0=max(0,int(min({a.p.x,b.p.x,c.p.x}))),x1=min(wd-1,int(max({a.p.x,b.p.x,c.p.x})));
    int y0=max(0,int(min({a.p.y,b.p.y,c.p.y}))),y1=min(ht-1,int(max({a.p.y,b.p.y,c.p.y})));
    for(int j=y0;j<=y1;j++)for(int i=x0;i<=x1;i++){
        float x=i+.5f-a.p.x,y=j+.5f-a.p.y;
        float v=(x*ac.y-y*ac.x)/d,w=(y*ab.x-x*ab.y)/d,u=1-v-w;
        if(v<0||w<0||u<0)continue;
        float z=a.p.z*u+b.p.z*v+c.p.z*w;
        Surface &s=screen[wd*j+i];if(z<=s.depth) continue;
        s.depth=z;
        s.rgb=shade(kind,norm(a.n*u+b.n*v+c.n*w),V{float(i)/wd*10,float(j)/wd*10,z},a.uv*u+b.uv*v+c.uv*w,a.world*u+b.world*v+c.world*w);
    }
}
void draw(const Camera &cam){
    float a=cam.angle;
    mesh.clear();body();wings(a);
    float tx=.54f+.064f*sinf(a-.55f),ty=.347f-.041f*cosf(a-.84f);
    float yaw=.59f+.11f*sinf(a),tilt=.726f+.132f*cosf(a+.5f),roll=.411f+.136f*sinf(a+.3f);
    float size=.069f+.0035f*cosf(a);
    auto orient=[&](V p){return rot(rot(rot(p,X,tilt),Y,yaw),Z,roll);};
    left=max(0,int((tx-.69f)*H));top=max(0,int((ty-.45f)*H));
    wd=AA*(min(W,int((tx+.65f)*H))-left);
    ht=AA*(min(H,int((ty+.49f)*H))-top);
    screen.assign(wd*ht,{});
    sun=norm(V{cam.sx-tx,ty-cam.sy,-.42});
    shine.x=3.95f+sinf(a-.85f)*3.56f;
    flash=.23f+.53f*sq(cosf(a-.54f));
    fill(depth.begin(),depth.end(),-1e5f);
    su=norm(cross(sun,Z));sv=cross(sun,su);
    for(auto &t:mesh)shadow(projectShadow(orient(t.p.pos)),projectShadow(orient(t.q.pos)),projectShadow(orient(t.r.pos)));
    auto project=[&](Vertex v){
        V p=orient(v.pos);float f=19.f/(19-p.z);
        return Projected{{((tx+size*p.x*f)*H-left)*AA,((ty-size*p.y*f)*H-top)*AA,p.z},orient(v.normal),v.uv,p};
    };
    for(auto &t:mesh)triangle(project(t.p),project(t.q),project(t.r),t.kind);
    parallelRows(ht/AA,[&](int j){
        for(int i=0;i<wd/AA;i++){
            V &c=pixels[(j+top)*W+i+left];
            int hits=0;V sum;
            for(int y=0;y<AA;y++)for(int x=0;x<AA;x++){
                const auto& s=screen[(AA*j+y)*wd+AA*i+x];if(s.depth>-1e5f){sum+=s.rgb;hits++;}
            }
            if(hits){
                float x=(i+left+.5f)/H,y=(j+top+.5f)/H;
                float back=gauss(hypotf(x-cam.sx,y-cam.sy)/.237f)*cam.sun;
                float limb=gauss((hypotf(x-cam.cx,y-cam.cy)-cam.R)/.081f);
                V light=V{36,58,87}*back+V{3,8,16}*limb;
                // Faint fringe on grazing bevels catching the rising sun.
                if(i+1<wd/AA && j+1<ht/AA){
                    int edge=(AA*j+1)*wd+AA*i+1;
                    float bias=screen[edge].depth-max(screen[edge+AA].depth,screen[edge+AA*wd].depth);
                    if(bias>.14f)light+=V{167,177,200}*(.25f+back*1.2f);
                }
                c=(c*float(AA*AA-hits)+sum+light*float(hits))/(AA*AA);
            }
        }
    });
}
}
void craft(const Camera &cam){spacecraft::draw(cam);}
