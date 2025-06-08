import numpy as np
import matplotlib as mpl
mpl.use('agg')
import matplotlib.pyplot as plt
import h5py
import cmasher as cmr

import matplotlib.patheffects as path_effects
from matplotlib.lines import Line2D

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
    all_grad = []
    all_size = []
    all_mass = []
    all_z    = []

    with h5py.File(file,'r') as f:

        for z in redshifts:
            this_redshift = f['z=%s'%z]

            these_grads  = np.ones(len(this_redshift.keys())) * np.nan
            these_sizes  = np.ones(len(this_redshift.keys())) * np.nan
            these_masses = np.ones(len(this_redshift.keys())) * np.nan
            these_z      = np.ones(len(this_redshift.keys())) * np.nan

            for index, subhalo in enumerate(this_redshift):
                these_grads[index]  = np.array(this_redshift[subhalo]['StarFormingRegion'])
                these_sizes[index]  = np.array(this_redshift[subhalo]['SFRHalfMassRad'])
                # these_sizes[index]  = np.array(this_redshift[subhalo]['StellarHalfMassRad'])
                these_masses[index] = np.array(this_redshift[subhalo]['StellarMass'])
                these_z[index]      = int(z)

            mask = ~np.isnan(these_grads)
            
            if sum(mask) >= 10:
                all_grad.extend( list(these_grads[mask])  )
                all_size.extend( list(these_sizes[mask])  )
                all_mass.extend( list(these_masses[mask]) )
                all_z   .extend( list(these_z[mask])      )
                
    all_grad, all_size, all_mass, all_z = np.array(all_grad), np.array(all_size), np.array(all_mass), np.array(all_z)
    no_nans = ~np.isnan(all_size) & ~np.isnan(all_mass) & ~np.isnan(all_grad)
    all_size, all_mass, all_z = all_size[no_nans], all_mass[no_nans], all_z[no_nans]
    return all_size, all_mass, all_z

def mk_histogram(ax,x,y,z,bins=100):
    Hist1, xedges, yedges = np.histogram2d(x,y,weights=z,bins=(bins,bins))
    Hist2, _     , _      = np.histogram2d(x,y,bins=[xedges,yedges])

    Hist1 = np.transpose(Hist1)
    Hist2 = np.transpose(Hist2)

    hist = Hist1/Hist2
    
    ax.pcolormesh(xedges,yedges,hist,cmap='cmr.pride',vmin=0,vmax=8,rasterized=True)

def violin(ax, ratios, masses, redshifts, m_center, dm, dz=0.0,
           marker='s', color='r', ls='', bin_center=0.0, save_sim=''):
    
    mass_mask = (masses > m_center - dm/2) & (masses < m_center + dm/2)
    
    ratios    = ratios[mass_mask]
    redshifts = redshifts[mass_mask]
    
    unique_redshifts = np.unique(redshifts)
    
    medians = []
    low     = []
    high    = []
    zs      = []
    
    for z in unique_redshifts:
        if len(ratios[redshifts == z]) > 10:
            grouped_ratios = ratios[redshifts == z]
            medians.append( np.median(grouped_ratios) )
            low    .append( np.percentile(grouped_ratios,16) )
            high   .append( np.percentile(grouped_ratios,84) )
            zs.append(z)

    np.save(f'./figure9_npy_data/{bin_center:0.1f}/{save_sim}/median_size.npy', medians)
    np.save(f'./figure9_npy_data/{bin_center:0.1f}/{save_sim}/16th_percentile_size.npy', low)
    np.save(f'./figure9_npy_data/{bin_center:0.1f}/{save_sim}/84th_percentile_size.npy', high)
    
    yerr = [
        np.array(medians) - np.array(low), 
        np.array(high) - np.array(medians)
    ]

    ax.errorbar(np.array(zs)+dz, medians, yerr=yerr, marker='none', color=color,
                    capsize=2, linestyle=ls)
    
print('Getting data')
print('\tTNG')
TNG_SIZE, TNG_MASS, TNG_Z = get_gradients('../diff_gradients/IllustrisTNG_L35n2160TNG_Gradients_publish.hdf5',
                                      redshifts = np.arange(0,9))
print('\tEAGLE')
EAG_SIZE, EAG_MASS, EAG_Z = get_gradients('../diff_gradients/Eagle_L68n1504FP_Gradients_publish.hdf5',
                                      redshifts = np.arange(0,9))
print('\tSIMBA')
SIM_SIZE, SIM_MASS, SIM_Z = get_gradients('../diff_gradients/Simba_L50n512FP_Gradients_publish.hdf5',
                                      redshifts = np.arange(0,9))
print('\tIllustris')
ILL_SIZE, ILL_MASS, ILL_Z = get_gradients('../diff_gradients/Illustris_L75n1820FP_Gradients_publish.hdf5',
                                      redshifts = np.arange(0,9))

fig, axs = plt.subplots(2,2,figsize=(10,6), sharex=True, sharey=True)
axs = axs.flatten()

start = 8.5
end   = 12.0
dm    = 1.0

centers = np.arange(start, end, dm)

N = 5
cmap = cmr.get_sub_cmap('cmr.copper', 0.3, 0.8, N=N)
newcolors = np.linspace(0, 1, N)
col = [ cmap(x) for x in newcolors[::] ]

label = [r'$10^{8.0}M_\odot \leq M_\star < 10^{9.0}$',
         r'$10^{9.0}M_\odot \leq M_\star < 10^{10.0}$',
         r'$10^{10.0}M_\odot \leq M_\star < 10^{11.0}$',
         r'$10^{11.0}M_\odot \leq M_\star < 10^{12.0}$',]

for index, m_center in enumerate(centers):
    violin(axs[index],EAG_SIZE,EAG_MASS,EAG_Z,m_center,dm,dz=0.04,marker='+',color=col[0],ls=':',
           bin_center=m_center, save_sim='EAGLE')
    violin(axs[index],ILL_SIZE,ILL_MASS,ILL_Z,m_center,dm,dz=-0.08,marker='d',color=col[1],ls='-',
           bin_center=m_center, save_sim='Illustris')
    violin(axs[index],TNG_SIZE,TNG_MASS,TNG_Z,m_center,dm,dz=0.08,marker='o',color=col[2],ls='--',
           bin_center=m_center, save_sim='TNG')
    violin(axs[index],SIM_SIZE,SIM_MASS,SIM_Z,m_center,dm,dz=-0.04,marker='x',color=col[3],ls='-.',
           bin_center=m_center, save_sim='SIMBA')
    
    axs[index].text(0.05,0.85,label[index],transform=axs[index].transAxes, color='k')
    
    if index == 3:
        line_styles = [
            ':','-','--','-.'
        ]
        handles = [Line2D([0], [0], linestyle=style, color=col[i], lw=2.5) for i, style in enumerate(line_styles)]
        labels  = [r'${\rm EAGLE}$', r'${\rm Illustris}$', r'${\rm TNG}$', r'${\rm SIMBA}$']

        leg = axs[index].legend(handles=handles, labels=labels, frameon=False,labelspacing=0.05,
                        handletextpad=0.5, handlelength=2.25, loc='lower left', fontsize=14)
        for i, text in enumerate(leg.get_texts()):
            text.set_color(col[i])

xmin, xmax = axs[0].get_xlim()
axs[0].set_xlim(xmax, xmin)

ymin, _ = axs[0].get_ylim()
# axs[0].set_ylim(ymin, 25)
axs[0].set_yscale('log')
    
for ax in [axs[0],axs[2]]:
    ax.set_ylabel(r'$R_{\rm SFR}~[{\rm kpc}]$')
for ax in [axs[2], axs[3]]:
    ax.set_xlabel(r'${\rm Redshift}$')

plt.tight_layout()
plt.subplots_adjust(wspace=0.05)

plt.savefig('appendix_E.pdf', bbox_inches='tight')