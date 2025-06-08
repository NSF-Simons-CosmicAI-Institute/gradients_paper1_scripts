import numpy as np
import matplotlib as mpl
mpl.use('agg')
import matplotlib.pyplot as plt
import h5py

def value(hdf5_value):
    return float(np.array(hdf5_value))

def get_info(file, redshifts=np.arange(0,9)):
    all_grads = []
    all_zs    = []
    with h5py.File(file,'r') as f:
        for z in redshifts:
            this_redshift = f['z=%s'%z]
            these_grads = np.ones(len(this_redshift.keys())) * np.nan
            these_zs    = np.ones(len(this_redshift.keys())) * np.nan
            for index, subhalo in enumerate(this_redshift):
                if 'Radius_inprime' not in this_redshift[subhalo].keys():
                    continue
                these_grads[index] = value(this_redshift[subhalo]['StarFormingRegion'])
                these_zs[index]    = int(z)
            all_grads.extend( list(these_grads) )
            all_zs.extend( list(these_zs) )
    return np.array(all_grads), np.array(all_zs)

file = 'IllustrisTNG_L35n2160TNG_Gradients_final.hdf5'
file = 'Simba_L50n512FP_Gradients_resolution.hdf5'
file = 'Eagle_L68n1504FP_Gradients_resolution.hdf5'
file = 'Illustris_L75n1820FP_Gradients_resolution.hdf5'

grads, zs = get_info(file, redshifts = np.arange(0,9))

mask = (zs > 2) & (zs < 5)
grads = grads[mask]
zs    = zs[mask]

for redshift in np.unique(zs):
    print(f'z={redshift}')
    these_grads = grads[zs == redshift]
    print(f'\tNumber Inverted: {sum(these_grads>=0):d}')
    print(f'\tNumber Total: {len(these_grads):d}')
    print(f'\tFrac Inverted: {(sum(these_grads>=0) / len(these_grads))*100:0.2f}')