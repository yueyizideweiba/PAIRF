"""Extra transfer check: a delayed follower can also yield to the crossing car.
Only the environment is changed, using the frozen selector as is."""
from pathlib import Path
code=Path(__file__).with_name('traffic12.py').read_text()
marker="        aa=np.where("
assert code.count(marker)==1
code=code.replace(marker,'''        if cross:
            # A second driver may notice the crossing on approach and brake.
            # No future ground truth or planner branch is used.
            dx=x[:,3]-x[:,2];dy=y[:,2]-y[:,3]
            arrival=dx/np.maximum(1.,v[:,2])
            tw=dy/np.maximum(.25,w[:,3])
            overlap=(dy>-3.225)&(tw-arrival<.65)&(tw-arrival>-.85)
            active=(dx>0)&(arrival<=2.2)&(w[:,3]>.3)&overlap
            safe=-np.minimum(5.,v[:,2]**2/(2*np.maximum(.1,dx-4.)))
            react[j,:,0]=np.where(active,np.minimum(react[j,:,0],safe),react[j,:,0])
        aa=np.where(''')
exec(compile(code,'mutual_driver','exec'))
