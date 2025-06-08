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

def value(hdf5_value):
    return float(np.array(hdf5_value))

def get_gradients( file, redshifts=np.arange(0,9) ):
    all_grad_SF = []
    all_grad_OE = []
    all_z       = []

    with h5py.File(file,'r') as f:

        for z in redshifts:
            this_redshift = f['z=%s'%z]

            these_gradients_SF = np.ones(len(this_redshift.keys())) * np.nan
            these_gradients_OE = np.ones(len(this_redshift.keys())) * np.nan
            these_z            = np.ones(len(this_redshift.keys())) * np.nan

            for index, subhalo in enumerate(this_redshift):
                these_gradients_SF[index] = value(this_redshift[subhalo]['StarFormingRegion']) 
                these_gradients_OE[index] = value(this_redshift[subhalo]['ObservationalEquiv']) 
                these_z[index] = int(z) 

            mask = ~np.isnan(these_gradients_SF) & ~np.isnan(these_gradients_OE)
                
            if sum(mask) >= 10:                
                all_grad_SF.extend( list(these_gradients_SF) )
                all_grad_OE.extend( list(these_gradients_OE) )
                all_z      .extend( list(these_z)            )
                
    all_grad_SF, all_grad_OE, all_z = np.array(all_grad_SF), np.array(all_grad_OE), np.array(all_z)
    no_nans = ~np.isnan(all_grad_SF) & ~np.isnan(all_grad_OE)
    all_grad_SF, all_grad_OE, all_z = all_grad_SF[no_nans], all_grad_OE[no_nans], all_z[no_nans]
    return all_grad_SF, all_grad_OE, all_z

def mk_histogram(ax,x,y,z,bins=100):
    Hist1, xedges, yedges = np.histogram2d(x,y,weights=z,bins=(bins,bins))
    Hist2, _     , _      = np.histogram2d(x,y,bins=[xedges,yedges])

    Hist1 = np.transpose(Hist1)
    Hist2 = np.transpose(Hist2)

    hist = Hist1/Hist2
    
    ax.pcolormesh(xedges,yedges,hist,cmap='cmr.pride',vmin=0,vmax=8,rasterized=True)

def violin(ax, ratios, redshifts, marker='s', color='r', save_sim='', save_type=''):
    redshifts, ratios = redshifts[~np.isnan(ratios)], ratios[~np.isnan(ratios)]
    
    unique_redshifts = np.unique(redshifts)
    grouped_ratios = [ratios[redshifts == z] for z in unique_redshifts]
    medians = [np.median(ratios[redshifts == z]) for z in unique_redshifts]
    low     = [np.percentile(ratios[redshifts == z],16) for z in unique_redshifts]
    high    = [np.percentile(ratios[redshifts == z],84) for z in unique_redshifts]
    
    np.save(f'./figure7_npy_data/{save_sim}/median_{save_type}.npy', medians)
    np.save(f'./figure7_npy_data/{save_sim}/16th_percentile_{save_type}.npy', low)
    np.save(f'./figure7_npy_data/{save_sim}/84th_percentile_{save_type}.npy', high)
    
    yerr = [
        np.array(medians) - np.array(low), 
        np.array(high) - np.array(medians)
    ]
    
    ax.errorbar(unique_redshifts, medians, yerr=yerr, marker=marker, color=color, capsize=2)
    
print('Getting data')
print('\tTNG')
TNG_SF, TNG_OE, TNG_Z = get_gradients('../diff_gradients/IllustrisTNG_L35n2160TNG_Gradients_publish.hdf5',
                                      redshifts = np.arange(0,9))
print('\tEAGLE')
EAG_SF, EAG_OE, EAG_Z = get_gradients('../diff_gradients/Eagle_L68n1504FP_Gradients_publish.hdf5',
                                      redshifts = np.arange(0,9))
print('\tSIMBA')
SIM_SF, SIM_OE, SIM_Z = get_gradients('../diff_gradients/Simba_L50n512FP_Gradients_publish.hdf5',
                                      redshifts = np.arange(0,9))
print('\tIllustris')
ILL_SF, ILL_OE, ILL_Z = get_gradients('../diff_gradients/Illustris_L75n1820FP_Gradients_publish.hdf5',
                                      redshifts = np.arange(0,9))

fig, axs = plt.subplots(1,4, figsize=(12,4), sharex=True, sharey=True)

violin(axs[0],EAG_SF,EAG_Z, marker='s', color='b', save_sim='EAGLE', save_type='SF_grad')
violin(axs[1],ILL_SF,ILL_Z, marker='s', color='b', save_sim='Illustris', save_type='SF_grad')
violin(axs[2],TNG_SF,TNG_Z, marker='s', color='b', save_sim='TNG', save_type='SF_grad')
violin(axs[3],SIM_SF,SIM_Z, marker='s', color='b', save_sim='SIMBA', save_type='SF_grad')

violin(axs[0],EAG_OE,EAG_Z, marker='o', color='r', save_sim='EAGLE', save_type='fixed_size_grad')
violin(axs[1],ILL_OE,ILL_Z, marker='o', color='r', save_sim='Illustris', save_type='fixed_size_grad')
violin(axs[2],TNG_OE,TNG_Z, marker='o', color='r', save_sim='TNG', save_type='fixed_size_grad')
violin(axs[3],SIM_OE,SIM_Z, marker='o', color='r', save_sim='SIMBA', save_type='fixed_size_grad')

axs[0].set_ylabel(r'${\rm Gradient~[dex/kpc]}$')
which = [r'${\rm EAGLE}$',r'${\rm Illustris}$', r'${\rm TNG}$', r'${\rm SIMBA}$']
for index, ax in enumerate(axs):
    ax.set_xlabel(r'${\rm Redshift}$')
    ax.axhline(0, color='k', linestyle=':', lw=2.5, alpha=0.5)
    ax.text(0.075,0.075,which[index],transform=ax.transAxes)

axs[0].text(0.075,0.225,r'${\rm Star\!-\!Forming~Region}$', color='b', transform=axs[0].transAxes)
axs[0].text(0.075,0.150,r'$[0.5\!-\!2.0]R_\star$', color='r', transform=axs[0].transAxes)

axs[0].set_xticks(np.arange(0,9,2))

ymin, ymax = axs[0].get_ylim()
axs[0].set_ylim(ymin, 0.05)

plt.tight_layout()
plt.subplots_adjust(wspace=0.025)

plt.savefig('appendix_B.pdf', bbox_inches='tight')