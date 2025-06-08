import sys, os
import numpy as np
import matplotlib as mpl
mpl.use('agg')
import matplotlib.pyplot as plt
import h5py
import cmasher as cmr

mpl.rcParams['font.size'] = 25
mpl.rcParams['axes.linewidth'] = 3
mpl.rcParams['xtick.direction'] = 'in'
mpl.rcParams['ytick.direction'] = 'in'
mpl.rcParams['xtick.minor.visible'] = 'true'
mpl.rcParams['ytick.minor.visible'] = 'true'
mpl.rcParams['xtick.major.width'] = 1.5*1.5
mpl.rcParams['ytick.major.width'] = 1.5*1.5
mpl.rcParams['xtick.minor.width'] = 1.0*1.5
mpl.rcParams['ytick.minor.width'] = 1.0*1.5
mpl.rcParams['xtick.major.size']  = 7.5*1.5
mpl.rcParams['ytick.major.size']  = 7.5*1.5
mpl.rcParams['xtick.minor.size']  = 3.5*1.5
mpl.rcParams['ytick.minor.size']  = 3.5*1.5
mpl.rcParams['xtick.top']   = True
mpl.rcParams['ytick.right'] = True  

mpl.rcParams['text.usetex'] = True
mpl.rcParams['font.family'] = 'serif'
mpl.rc('font',**{'family':'sans-serif','serif':['Times New Roman'],'size':15})
mpl.rc('text', usetex=True)


def get_gradients( file, redshifts=np.arange(0,9) ):
    all_grad = []
    all_mass = []
    all_z    = []

    with h5py.File(file,'r') as f:

        for z in redshifts:
            this_redshift = f['z=%s'%z]

            these_grads  = np.ones(len(this_redshift.keys())) * np.nan
            these_masses = np.ones(len(this_redshift.keys())) * np.nan
            these_z      = np.ones(len(this_redshift.keys())) * np.nan

            for index, subhalo in enumerate(this_redshift):
                these_grads[index]  = np.array(this_redshift[subhalo]['StarFormingRegion'])
                these_masses[index] = np.array(this_redshift[subhalo]['StellarMass'])
                these_z[index]      = int(z)

            mask = ~np.isnan(these_grads)
            
            if sum(mask) >= 10:
                all_grad.extend( list(these_grads[mask])  )
                all_mass.extend( list(these_masses[mask]) )
                all_z   .extend( list(these_z[mask])      )
                
    all_grad, all_mass, all_z = np.array(all_grad), np.array(all_mass), np.array(all_z)
    no_nans = ~np.isnan(all_mass) & ~np.isnan(all_grad)
    all_grad, all_mass, all_z = all_grad[no_nans], all_mass[no_nans], all_z[no_nans]
    return all_grad, all_mass, all_z

print('Getting data')
print('\tTNG')
TNG_GRAD, TNG_MASS, TNG_Z = get_gradients('../diff_gradients/IllustrisTNG_L35n2160TNG_Gradients_publish.hdf5',
                                      redshifts = np.arange(0,9))
print('\tEAGLE')
EAG_GRAD, EAG_MASS, EAG_Z = get_gradients('../diff_gradients/Eagle_L68n1504FP_Gradients_publish.hdf5',
                                      redshifts = np.arange(0,9))
print('\tSIMBA')
SIM_GRAD, SIM_MASS, SIM_Z = get_gradients('../diff_gradients/Simba_L50n512FP_Gradients_publish.hdf5',
                                      redshifts = np.arange(0,9))
print('\tIllustris')
ILL_GRAD, ILL_MASS, ILL_Z = get_gradients('../diff_gradients/Illustris_L75n1820FP_Gradients_publish.hdf5',
                                      redshifts = np.arange(0,9))


fig, axs = plt.subplots(2,2,figsize=(10,6), sharex=True, sharey=True)
axs = axs.flatten()


def plot_at_fixed_z(ax, gradients, masses, zs, mmin=8.0, mmax=12.0):
    
    cmap = cmr.get_sub_cmap('cmr.guppy', 0.0, 1.0, N=9)
    newcolors = np.linspace(0, 1, 9)
    colors = [ cmap(x) for x in newcolors[::-1] ]
    
    all_zs = np.unique(zs)
    
    for z in all_zs:
        these_gradients = gradients[zs == z]
        these_masses    = masses[zs==z]
        if len(these_gradients) > 10:
            dm = 1.0
            ms = np.arange(mmin+dm/2,12.0,dm)
            gs = np.zeros(len(ms))
            for index, m in enumerate(ms):
                within_dm = (these_masses < m + dm/2) & (these_masses > m-dm/2)
                if sum(within_dm) > 10:
                    gs[index] = np.median(these_gradients[within_dm])
                else:
                    gs[index] = np.nan
                
            if sum(~np.isnan(gs)) == 1:
                ax.scatter(ms, gs, alpha=0.5, marker='s', color=colors[int(z)], s=30)
            else:
                ax.plot(ms, gs, alpha=0.5, color=colors[int(z)], lw=3)            
    return

plot_at_fixed_z(axs[0], EAG_GRAD, EAG_MASS, EAG_Z, mmin=9.0)
plot_at_fixed_z(axs[1], ILL_GRAD, ILL_MASS, ILL_Z, mmin=9.0)
plot_at_fixed_z(axs[2], TNG_GRAD, TNG_MASS, TNG_Z, mmin=8.0)
plot_at_fixed_z(axs[3], SIM_GRAD, SIM_MASS, SIM_Z, mmin=10.0)

labels = [r'${\rm EAGLE}$', r'${\rm Illustris}$', r'${\rm TNG}$', r'${\rm SIMBA}$']
for index, ax in enumerate(axs):
    ax.text(0.95,0.1,labels[index],transform=ax.transAxes, ha='right')
    ax.axhline(0.0, color='gray', alpha=0.5, ls='--')

cmap = cmr.get_sub_cmap('cmr.guppy', 0.0, 1.0, N=9)
newcolors = np.linspace(0, 1, 9)
colors = [ cmap(x) for x in newcolors[::-1] ]
for z in range(9):
    axs[1].text(1.05,0.95-z*0.075,r'$z=%d$' %z, transform=axs[1].transAxes, color=colors[int(z)])
    
for ax in [axs[3],axs[2]]:
    ax.set_xlabel(r'$\log(M_\star~[M_\odot])$')
for ax in [axs[0], axs[2]]:
    ax.set_ylabel(r'${\rm Gradient~[dex/kpc]}$')
    
axs[0].set_xlim(7.85,12.15)
    
plt.tight_layout()
plt.subplots_adjust(wspace=0.05)
plt.savefig('appendix_D.pdf',bbox_inches='tight')
            