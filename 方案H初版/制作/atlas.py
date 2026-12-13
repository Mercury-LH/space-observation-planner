"""Build the lighting maps for the orbital film. Run from this directory."""
from pathlib import Path
import cv2 as cv
import numpy as np
from subprocess import run

sources = {
    'cloud-low': 'https://assets.science.nasa.gov/content/dam/science/esd/eo/content-feature/bluemarble/images/cloud_combined_2048.jpg',
    'day': 'https://assets.science.nasa.gov/content/dam/science/esd/eo/images/bmng/bmng-topography/august/world.topo.200408.3x5400x2700.jpg',
    'sky': 'https://svs.gsfc.nasa.gov/vis/a000000/a003600/a003615/flat_earth_Largest_still.0330.jpg',
    'night': 'https://assets.science.nasa.gov/content/dam/science/esd/eo/images/imagerecords/144000/144898/BlackMarble_2016_3km.jpg',
    'asia': 'https://assets.science.nasa.gov/content/dam/science/esd/eo/images/imagerecords/144000/144898/BlackMarble_2016_D1.jpg'
}
Path('source').mkdir(exist_ok=True)
Path('maps').mkdir(exist_ok=True)
for name,url in sources.items():
    p = Path('source',name+'.jpg')
    if not p.exists(): run(['curl','-fsSL','--retry','2',url,'-o',str(p)],check=True)

def write(name, a):
    with open('maps/'+name,'wb') as f:
        np.array(a.shape[:2][::-1],np.int32).tofile(f)
        np.clip(a,0,255).astype('uint8').tofile(f)
def blur(a,s):return cv.GaussianBlur(a,(0,0),s)
def shrink(a,q):return cv.resize(a,(a.shape[1]//q,a.shape[0]//q),interpolation=cv.INTER_AREA)
def make_lights(name,a,q):
    # The red channel separates towns from the cool blue basemap and sea.
    values=np.uint8(np.clip((np.arange(256)-38)*1.24,0,255))
    l=cv.LUT(a,values)
    for k in range(q): l=shrink(l,2)
    write(name,l)
    write(name+'-bloom',blur(shrink(l,4),2.1))
make_lights('lights',cv.imread('source/night.jpg')[:,:,2],0)
make_lights('coast',cv.imread('source/asia.jpg')[:,:,2],1)

day=cv.imread('source/day.jpg')
write('terrain',cv.cvtColor(day,cv.COLOR_BGR2GRAY))
a=cv.imread('source/sky.jpg')
# The red-free blue band of the CPC composite mainly records cloud reflectance.
blue=a[:,:,0].astype('float32')
land=cv.resize(day[:,:,0],blue.shape[::-1]).astype('float32')
cloud=np.clip(blue-.7*land-22,0,230)*1.1
cloud=np.clip(cloud+.6*(cloud-blur(cloud,2)),0,255)
write('clouds',cloud)
del a,blue,cloud,land,day
rng=np.random.default_rng(8149)
def noise(n):
    base=rng.standard_normal((n,n*2),dtype=np.float32)
    return cv.resize(base,(4096,2048),interpolation=cv.INTER_CUBIC)
# A faint diagonal galactic dust lane. The stars are generated separately.
y,x=np.mgrid[0:2048,0:4096].astype('float32')/2048
w=noise(6)*.06+noise(17)*.023
lane=(y-.36+.57*(x-.48)+w)
dust=sum(noise(i)*(.78**k) for k,i in enumerate([8,17,34,64,128,256,512,1024,1800]))
d=np.exp(-np.abs(lane)*6.5)*np.maximum(0,(dust+3.1)/3.3)**2
d=d*(1-.83*np.exp(-np.abs(lane+.011*dust)*52))
write('dust',17*d+np.maximum(0,dust+3)*1.7)

write('mist',cv.imread('source/cloud-low.jpg',0))
