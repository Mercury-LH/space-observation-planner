// Project a set of inclined orbits in the same camera as the Earth. The
// night side hides the back half of each track. Angular rates are integer
// multiples of the shot frequency so every point crosses the cut smoothly.
void glint(float x,float y,float strength,float size=1.f){
    float scale=H/1080.f*size,rx=x*H,ry=y*H;
    int r=ceilf(29*scale);if(rx<-r||rx>W+r||ry<-r||ry>H+r)return;
    for(int j=max(0,int(ry)-r);j<min(H,int(ry)+r+1);j++)for(int i=max(0,int(rx)-r);i<min(W,int(rx)+r+1);i++){
        float u=(i+.5f-rx)/scale,v=(j+.5f-ry)/scale,d=u*u+v*v;
        pixels[j*W+i]+=(V{188,214,238}*(2.4f*expf(-d/3.5f)+.29f*gauss(v/.84f)*gauss(u/14.f))
          +V{48,125,198}*(.85f*expf(-d/36)+.18f*expf(-d/186)))*strength;
    }
}
void paths(const Camera& cam){
    auto ring=[&](float radius,float incline,float rotation,float phase,int count,float strength){
        float r=cam.R,F=sqrtf(2.8f*2.8f-1);
        V ex={cosf(rotation),sinf(rotation),0},ey={-sinf(rotation)*sinf(incline),cosf(rotation)*sinf(incline),cosf(incline)};
        auto map=[&](float u){
            V t=(ex*cosf(u)+ey*sinf(u))*radius;
            float k=F*r/(2.8f-t.z);
            return V{cam.cx+t.x*k,cam.cy-t.y*k,t.z};
        };
        auto vis=[&](V p){
            float alt=hypotf(p.x-cam.cx,p.y-cam.cy)-r;
            return max(smooth(.28,.44,p.z),smooth(.001,.008,alt))*smooth(1.46,1.08,p.x);
        };
        int n=H*20;V prev=map(-TAU/n);
        for(int i=0;i<n;i++){
            float u=i*TAU/n;V p=map(u);
            float ds=hypotf(p.x-prev.x,p.y-prev.y);prev=p;
            if(p.x<0||p.y<0||p.x>1.5||p.y>1.001)continue;
            float alpha=vis(p)*strength;
            float tail=frac((phase-u)*count/TAU)*TAU/count;
            float weight=alpha*(.22f+.13f*gauss((p.x-.65f)*2)+.98f*expf(-tail*19));
            float fx=p.x*H-.5f,fy=p.y*H-.5f,ls=H/1080.f;
            for(int j=max(0,int(fy)-1);j<=min(H-1,int(fy)+2);j++)
            for(int l=max(0,int(fx)-1);l<=min(W-1,int(fx)+2);l++){
                float fw=.17f+.29f*ls;
                float light=expf(-.5f*(sq(j-fy)+sq(l-fx))/(fw*fw))/(TAU*fw*fw);
                pixels[j*W+l]+=V{145,204,251}*(weight*ds*H*ls*light);
            }
        }
        for(int k=0;k<count;k++){
            V p=map(phase+TAU*k/count);
            glint(p.x,p.y,vis(p)*strength,.86f+.19f*p.z);
        }
    };
    float a=cam.angle;
    ring(1.136f,.872f,.53f+.021f*sinf(a),1.94f+a/5,5,.82f);
    ring(1.187f,.65f,-.79f+.027f*cosf(a),2.02f+a/4,4,.63f);
    ring(1.262f,1.31f,-.51f+.018f*sinf(a),2.01f+a/3,3,.43f);
}
