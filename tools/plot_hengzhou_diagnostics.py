"""Plot reduced diagnostic rasters without presenting them as verified flood maps."""
from pathlib import Path
import argparse
import numpy as np
import rasterio
from rasterio.enums import Resampling
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap,BoundaryNorm
from matplotlib.patches import Patch

def read_preview(path):
 with rasterio.open(path) as ds:
  if ds.crs is None:raise ValueError('explicit grid CRS required')
  a=ds.read(1,out_shape=(max(1,ds.height//8),max(1,ds.width//8)),resampling=Resampling.nearest)
  return np.ma.masked_equal(a,255),[ds.bounds.left/1000,ds.bounds.right/1000,ds.bounds.bottom/1000,ds.bounds.top/1000],str(ds.crs)

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--sar-change',type=Path,required=True);ap.add_argument('--optical',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);a=ap.parse_args()
 if a.output.exists():raise ValueError('refuse overwrite')
 sar,extent,crs=read_preview(a.sar_change);opt,e2,c2=read_preview(a.optical)
 if e2!=extent or crs!=c2:raise ValueError('map grids do not match')
 fig,axes=plt.subplots(1,2,figsize=(13,6),constrained_layout=True)
 colors=[['#f4f3ed','#277da1','#d1495b','#edae49'],['#f4f3ed','#277da1']]
 labels=[['Other observed','Persistent dark-water candidate','New dark-water candidate','Retreated dark-water candidate'],['Other clear pixels','Index-water candidate']]
 for ax,z,palette,names,title in zip(axes,[sar,opt],colors,labels,['SAR: 2026-07-04 to 2026-07-16\nVV <= -16 dB and VH <= -24 dB','S2: 2026-07-13\nMNDWI > 0 and NDWI > 0; clear-quality pixels']):
  cm=ListedColormap(palette);cm.set_bad('#999999');ax.imshow(z,cmap=cm,norm=BoundaryNorm(np.arange(-.5,len(palette)+.5),len(palette)),extent=extent,origin='upper',interpolation='nearest');ax.set_title(title,fontsize=11);ax.set_xlabel('Easting (km)');ax.set_ylabel('Northing (km)');ax.legend(handles=[Patch(color=c,label=n) for c,n in zip(palette,names)]+[Patch(color='#999999',label='Unobserved / excluded quality')],loc='upper center',bbox_to_anchor=(.5,-.12),fontsize=8,frameon=False,ncol=2)
 fig.suptitle('UNVALIDATED WATER CANDIDATES | Repository observation dates\n'+crs+' | Study rectangle, not administrative boundary | Nearest-neighbour preview',fontsize=12)
 a.output.parent.mkdir(parents=True,exist_ok=True);fig.savefig(a.output,dpi=170,bbox_inches='tight');plt.close(fig);print(a.output)
if __name__=='__main__':main()
