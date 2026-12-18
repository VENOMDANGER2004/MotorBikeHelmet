import * as THREE from 'three'

// Horizontal sections of a full-face shell. Zero azimuth points forward.
// Each ring describes side radius, back depth, front depth, height and chin drop.
const rings = [
  [0,0,0,1.08,0], [.24,.34,.20,1.05,0], [.58,.77,.55,.91,.04],
  [.82,1.01,.84,.68,.06], [.96,1.13,1.04,.39,.09],
  [1,1.17,1.15,.18,.12], [1.01,1.16,1.245,-.10,.16],
  [.98,1.10,1.33,-.32,.22], [.94,1.01,1.36,-.48,.30],
  [.89,.86,1.30,-.63,.37], [.84,.78,1.20,-.70,.39],
  [.78,.72,1.06,-.69,.30]
]

const clamp = (n,min,max) => Math.min(max,Math.max(min,n))
function surface(theta,t,lift=0) {
  const i=Math.min(10,Math.floor(t))
  const [rx,back,front,y,drop]=rings[i].map((_,k)=>{
    const [a,b,c,d]=[-1,0,1,2].map(j=>rings[clamp(i+j,0,11)][k])
    const u=t-i
    return b+.5*u*((c-a)+u*((2*a-5*b+4*c-d)+u*(3*(b-c)+d-a)))
  })
  const s=Math.sin(theta), f=Math.cos(theta), z=Math.max(f,0)
  return new THREE.Vector3((rx+lift)*s*(1-.16*z**2*Math.max(0,t-6)/5),
    y - drop*z*z + .17*Math.min(f,0)**2*drop,
    ((f<0?back:front)+lift)*f)
}

// A small studio reflection shader keeps the viewer free of HDR downloads.
function finish(paint,gloss=1) {
  return new THREE.ShaderMaterial({
    uniforms:{paint:{value:new THREE.Color(paint)},gloss:{value:gloss}},
    side:THREE.DoubleSide,
    vertexShader:`
      varying vec3 n;
      varying vec3 v;
      void main(){
        vec4 p=modelViewMatrix*vec4(position,1.);
        n=normalMatrix*normal;
        v=-p.xyz;
        gl_Position=projectionMatrix*p;
      }`,
    fragmentShader:`
      varying vec3 n;
      varying vec3 v;
      uniform vec3 paint;
      uniform float gloss;
      void main(){
        vec3 N=normalize(n), V=normalize(v);
        if(dot(V,N)<0.) N=-N;
        vec3 r=reflect(-V,N);
        float rim=pow(1.-max(dot(N,V),0.),3.);
        float top=smoothstep(.64,.7,r.y)*smoothstep(-.7,-.3,r.x)*(1.-smoothstep(.2,.25,r.x));
        float stripe=pow(max(0.,1.-abs(r.y+r.x*.26-.36)),95.);
        float window=smoothstep(.85,.95,r.x)*(1.-smoothstep(.32,.43,abs(r.y)));
        float broad=pow(max(dot(N,normalize(vec3(-.48,.7,.6))),0.),7.);
        vec3 color=paint*(.15+.85*max(0.,N.y+.35));
        color+=gloss*(.08*broad+.29*top+.48*stripe+.21*window+.14*rim);
        color+=vec3(1.,.1,.002)*gloss*(.25*rim+.16*pow(max(0.,-r.y),6.));
        if(gloss>1.){
          float band=abs(r.y-r.x*.37-.21);
          color=paint*.09+vec3(1.,.14,.006)*(.08+pow(max(0.,1.-band),6.)*.93);
          color+=vec3(1.,.53,.12)*(.8*pow(max(0.,1.-band),84.)+.27*window+.42*rim);
          color*=.38+.62*smoothstep(-.35,.65,r.z);
          color+=.29*stripe;
        }
        gl_FragColor=vec4(color,1.);
        #include <colorspace_fragment>
      }`
  })
}

export function makeHelmet() {
  const helmet=new THREE.Group()
  const shell=finish(0x191b21,.65), visor=finish(0x271816,1.1)
  const accent=finish(0xff4400,.4), trim=finish(0x060606,.16), steel=finish(0x818486,.95)
  const mesh=(geo,material)=>{
    const object=new THREE.Mesh(geo,material)
    helmet.add(object)
    return object
  }
  function patch(material,point,cols=64,rows=12) {
    const pos=[],indices=[]
    for(let y=0;y<=rows;y++) {
      for(let x=0;x<=cols;x++) {
        pos.push(...point(x/cols,y/rows).toArray())
        const i=y*(cols+1)+x
        if(x<cols && y<rows) indices.push(i,i+cols+1,i+1,i+1,i+cols+1,i+cols+2)
      }
    }
    const geometry=new THREE.BufferGeometry()
    geometry.setAttribute('position',new THREE.Float32BufferAttribute(pos,3))
    geometry.setIndex(indices)
    geometry.computeVertexNormals()
    return mesh(geometry,material)
  }
  patch(shell,(u,v)=>surface((u-.5)*Math.PI*2,v*11),112,56)
  patch(trim,(u,v)=>surface((u-.5)*Math.PI*2,10+v,.015),96)
  patch(trim,(u,v)=>{
    const a=surface(u*Math.PI*2,11)
    return new THREE.Vector3(a.x*v,a.y,a.z*v)
  })
  // Shield tapers into two circular, recessed hinge assemblies.
  function shield(u,v,offset) {
    const side=2*u-1
    const edge=Math.pow(Math.abs(side),3)
    const top=4.12+edge*.33, bottom=7.32-edge*1.72
    return surface(side*(1.45-.1*v),top+(bottom-top)*v,offset)
  }
  patch(trim,(u,v)=>shield(u,v,.03))
  patch(visor,(u,v)=>shield(.01+.98*u,.045+.89*v,.051))
  patch(accent,(u,v)=>shield(.03+.94*u,.94+.018*v,.055))
  patch(trim,(u,v)=>surface((u-.5)*.64,7.64+.9*v+.45*Math.abs(2*u-1),.022))
  for(let k=0;k<3;k++) {
    patch(shell,(u,v)=>surface((u-.5)*.57,7.74+.28*k+.115*v+.45*Math.abs(2*u-1),.046),28,3)
  }
  patch(shell,(u,v)=>{
    const t=2.7+v*1.4
    const p=surface(Math.PI+(u-.5)*1.75,t,.018)
    p.z-=.27*Math.sin(Math.PI*v)*Math.sin(Math.PI*u)
    return p
  })
  for(const sign of [-1,1]) {
    for(const [radius,x,material] of [[.19,1,trim],[.145,1.03,steel],[.115,1.06,trim],[.06,1.08,steel],[.029,1.10,trim]]) {
      const disk=mesh(new THREE.CylinderGeometry(radius,radius,.035,48),material)
      disk.rotation.z=Math.PI/2
      disk.position.set(sign*x,.16,.19)
    }
    patch(accent,(u,v)=>surface(sign*(.3+u*2.5),9.5-1.55*u+.24*v,.026))
    patch(steel,(u,v)=>surface(sign*(.5+u*2.1),9.22-1.55*u+.055*v,.023))
    patch(trim,(u,v)=>surface(sign*(.42+.18*v+.11*u),3.9-u*1.95,.024),24,6)
    patch(accent,(u,v)=>surface(sign*(.44+.04*v+.11*u),3.78-u*1.55,.04),24,4)
    for(let j=0;j<3;j++) {
      patch(trim,(u,v)=>surface(sign*(1.54+.5*u+.15*j),6.35+.34*j-.82*u+.16*v,.018),24,3)
    }
  }
  return helmet
}
