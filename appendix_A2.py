import matplotlib as mpl
mpl.use('agg')
import numpy as np
import matplotlib.pyplot as plt
import h5py
import cmasher as cmr

import matplotlib.patheffects as path_effects
from matplotlib.lines import Line2D
from gradients_functions import *

print('Getting Data...')
print('\t50-1')
grad_51, mass_51, SFRs_51, RSHM_51, RSFR_51, Z_51 = get_info( 
    '../diff_gradients/IllustrisTNG_L35n2160TNG_Gradients_publish.hdf5', redshifts = np.arange(0,9)
)
print('\t50-2')
grad_TNG, mass_TNG, SFRs_TNG, RSHM_TNG, RSFR_TNG, Z_TNG = get_info( 
    'IllustrisTNG_L35n1080TNG_Gradients_publish.hdf5', redshifts = np.arange(0,9)
)
print('\t50-3')
grad_EAGLE, mass_EAGLE, SFRs_EAGLE, RSHM_EAGLE, RSFR_EAGLE, Z_EAGLE = get_info( 
    'IllustrisTNG_L35n540TNG_Gradients_publish.hdf5', redshifts = np.arange(0,9)
)
print('\t100-1')
grad_SIMBA, mass_SIMBA, SFRs_SIMBA, RSHM_SIMBA, RSFR_SIMBA, Z_SIMBA = get_info( 
    'IllustrisTNG_L75n1820TNG_Gradients_publish.hdf5', redshifts = np.arange(0,9)
)
print('\t100-2')
grad_ILL, mass_ILL, SFRs_ILL, RSHM_ILL, RSFR_ILL, Z_ILL = get_info( 
    'IllustrisTNG_L75n910TNG_Gradients_publish.hdf5', redshifts = np.arange(0,9)
)
print('\t300-1')
grad_MAG, mass_MAG, SFRs_MAG, RSHM_MAG, RSFR_MAG, Z_MAG = get_info( 
    'IllustrisTNG_L205n2500TNG_Gradients_publish.hdf5', redshifts = np.arange(0,9)
)

def plot_main( ax, x,y,y_down,y_up,color,marker ):
    
    ax.errorbar( x, y, yerr=(y-y_down,y_up-y), capsize=4, color=color, marker=marker, linestyle='none' )

def modified_summary(all_grad, all_mass, m_center, dm):
    
    zs = np.arange(0,9)
    means     = np.zeros(len(zs)) * np.nan
    stds_up   = np.zeros(len(zs)) * np.nan
    stds_down = np.zeros(len(zs)) * np.nan
    counts    = np.zeros(len(zs)) * np.nan

    for index, these_gradients in enumerate(all_grad):    
        these_masses    = np.array(all_mass[index])
        these_gradients = np.array(these_gradients)
        
        mass_mask = (these_masses > m_center - dm/2) & (these_masses < m_center + dm/2)
        
        these_gradients = these_gradients[mass_mask]
        mask = ~np.isnan( these_gradients )
        
        if sum(mask) >= 10:
            means    [index] = np.nanmedian( these_gradients )
            stds_up  [index] = np.nanpercentile( these_gradients, 84 )
            stds_down[index] = np.nanpercentile( these_gradients, 16 )
            counts   [index] = sum(mask)
    
    means     = np.array(means)
    stds_up   = np.array(stds_up)
    stds_down = np.array(stds_down)
    counts    = np.array(counts)
    
    return means, stds_up, stds_down, counts
    
start = 8.5
end   = 12.0
dm    = 1.0

centers = np.arange(start, end, dm)

N = 6
cmap = cmr.get_sub_cmap('cmr.infinity', 0.3, 0.8, N=N)
newcolors = np.linspace(0, 1, N)
col = [ cmap(x) for x in newcolors[::] ]

print('Reducing Data...')

fig, axs = plt.subplots(2,2,figsize=(10,6), sharex=True, sharey=True)
axs = axs.flatten()

label = [r'$10^{8.0}M_\odot \leq M_\star < 10^{9.0}$',
         r'$10^{9.0}M_\odot \leq M_\star < 10^{10.0}$',
         r'$10^{10.0}M_\odot \leq M_\star < 10^{11.0}$',
         r'$10^{11.0}M_\odot \leq M_\star < 10^{12.0}$',]

slopes = [0.00, -0.015, -0.030, -0.015]

def err_bar(ax, mean, low, high, color, ls='', shift=0):
    x = np.arange(len(mean)) + shift
    err_d = mean - low
    err_u = high - mean
    
    ax.errorbar(x, mean, yerr=[err_d, err_u], color=color, linestyle=ls,
                marker=None, linewidth=2.5, capsize=3)

for index, m_center in enumerate(centers):
    print(m_center)
    color = col[index]
    ax    = axs[index]

    mean_51 , std_up_51 , std_down_51 , count_51  = modified_summary(grad_51   , mass_51   , m_center, dm) #50-1
    mean_TNG, std_up_TNG, std_down_TNG, count_TNG = modified_summary(grad_TNG  , mass_TNG  , m_center, dm) #50-2
    mean_EAG, std_up_EAG, std_down_EAG, count_EAG = modified_summary(grad_EAGLE, mass_EAGLE, m_center, dm) #50-3
    mean_SIM, std_up_SIM, std_down_SIM, count_SIM = modified_summary(grad_SIMBA, mass_SIMBA, m_center, dm) #100-1
    mean_ILL, std_up_ILL, std_down_ILL, count_ILL = modified_summary(grad_ILL  , mass_ILL  , m_center, dm) #100-2
    mean_MAG, std_up_MAG, std_down_MAG, count_MAG = modified_summary(grad_MAG  , mass_MAG  , m_center, dm) #300-1

    x = mean_51[~np.isnan(mean_51)]
    n = count_51[~np.isnan(mean_51)]
    if len(x) > 0:
        reg, inter = np.polyfit(np.arange(0,len(x)),x,1, w=n)
        print(f'\t50-1: {reg:0.3f}')
    x = mean_TNG[~np.isnan(mean_TNG)]
    n = count_TNG[~np.isnan(mean_TNG)]
    if len(x) > 0:
        reg, inter = np.polyfit(np.arange(0,len(x)),x,1, w=n)
        print(f'\t50-2: {reg:0.3f}')
    x = mean_EAG[~np.isnan(mean_EAG)]
    n = count_EAG[~np.isnan(mean_EAG)]
    if len(x) > 0:
        reg, inter = np.polyfit(np.arange(0,len(x)),x,1, w=n)
        print(f'\t50-3: {reg:0.3f}')
    x = mean_SIM[~np.isnan(mean_SIM)]
    n = count_SIM[~np.isnan(mean_SIM)]
    if len(x) > 0:
        reg, inter = np.polyfit(np.arange(0,len(x)),x,1, w=n)
        print(f'\t100-1: {reg:0.3f}')
    x = mean_ILL[~np.isnan(mean_ILL)]
    n = count_ILL[~np.isnan(mean_ILL)]
    if len(x) > 0:
        reg, inter = np.polyfit(np.arange(0,len(x)),x,1, w=n)
        print(f'\t100-2: {reg:0.3f}')
    x = mean_MAG[~np.isnan(mean_MAG)]
    n = count_MAG[~np.isnan(mean_MAG)]
    if len(x) > 0:
        reg, inter = np.polyfit(np.arange(0,len(x)),x,1, w=n)
        print(f'\t300-1: {reg:0.3f}')

    uppers  = [std_up_TNG, std_up_EAG, std_up_SIM, std_up_ILL]
    lowers  = [std_down_TNG, std_down_EAG, std_down_SIM, std_down_ILL]
    medians = [mean_TNG, mean_EAG, mean_SIM, mean_ILL]

    highs   = np.nanmax(uppers, axis=0)
    lows    = np.nanmin(lowers, axis=0)
    medians = np.nanmedian(medians, axis=0)

    x = np.arange(0,len(medians))
    
    ax.axhline(0, color='k', linestyle=':', lw=2.5, alpha=0.5)

    ax.text(0.95,0.85,label[index],transform=ax.transAxes, ha='right', color='k')
    
    if len(mean_51) > 0:
        err_bar(ax, mean_51, std_down_51, std_up_51, col[0], ls=':', shift=0.09) # 50-1
    if len(mean_SIM) > 0:
        err_bar(ax, mean_SIM, std_down_SIM, std_up_SIM, col[1], ls='-',shift=-0.06) # 100-1
    if len(mean_TNG) > 0:
        err_bar(ax, mean_TNG, std_down_TNG, std_up_TNG, col[2], ls='--',shift=0.06) # 50-2
    if len(mean_MAG) > 0:
        err_bar(ax, mean_MAG, std_down_MAG, std_up_MAG, col[3], ls=':', shift=-0.09) # 300-1
    if len(mean_ILL) > 0:
        err_bar(ax, mean_ILL, std_down_ILL, std_up_ILL, col[4], ls='-', shift=-0.03) # 100-2
    if len(mean_EAG) > 0:
        err_bar(ax, mean_EAG, std_down_EAG, std_up_EAG, col[5], ls='--', shift=0.03) # 50-3
    
        
    if index == 3:
        line_styles = [
            ':','-','--',':','-','--'
        ]
        handles = [Line2D([0], [0], linestyle=style, color=col[i], lw=2.5) for i, style in enumerate(line_styles)]
        labels  = [r'${\rm TNG50\!-\!1}$' , r'${\rm TNG100\!-\!1}$', r'${\rm TNG50\!-\!2}$' ,
                   r'${\rm TNG300\!-\!1}$', r'${\rm TNG100\!-\!2}$', r'${\rm TNG50\!-\!3}$']

        leg = ax.legend(handles=handles, labels=labels, frameon=False,labelspacing=0.05,
                        handletextpad=0.5, handlelength=2.25, loc='lower left', fontsize=14)
        for i, text in enumerate(leg.get_texts()):
            text.set_color(col[i])

xmin, xmax = ax.get_xlim()
ax.set_xlim(9.25, xmin)
ax.set_ylim(-0.59,0.275)

for ax in [axs[0],axs[2]]:
    ax.set_ylabel(r'${\rm Gradient~[dex/kpc]}$')
for ax in [axs[2], axs[3]]:
    ax.set_xlabel(r'${\rm Redshift}$')

plt.tight_layout()
print('Saving Plot...')

plt.savefig(f'appendix_A2.pdf', bbox_inches='tight')
