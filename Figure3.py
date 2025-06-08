import matplotlib as mpl
mpl.use('agg')
import numpy as np
import matplotlib.pyplot as plt
import h5py
import cmasher as cmr

import matplotlib.patheffects as path_effects
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from gradients_functions import *

import mass_obs as observations

print('Getting Data...')
print('\tTNG')
grad_TNG, mass_TNG, SFRs_TNG, RSHM_TNG, RSFR_TNG, Z_TNG = get_info( 
    '../diff_gradients/IllustrisTNG_L35n2160TNG_Gradients_publish.hdf5', redshifts = np.arange(0,9)
)
print('\tEAGLE')
grad_EAGLE, mass_EAGLE, SFRs_EAGLE, RSHM_EAGLE, RSFR_EAGLE, Z_EAGLE = get_info( 
    '../diff_gradients/Eagle_L68n1504FP_Gradients_publish.hdf5', redshifts = np.arange(0,9)
)
print('\tSIMBA')
grad_SIMBA, mass_SIMBA, SFRs_SIMBA, RSHM_SIMBA, RSFR_SIMBA, Z_SIMBA = get_info( 
    '../diff_gradients/Simba_L50n512FP_Gradients_publish.hdf5', redshifts = np.arange(0,9)
)
print('\tIllustris')
grad_ILL, mass_ILL, SFRs_ILL, RSHM_ILL, RSFR_ILL, Z_ILL = get_info( 
    '../diff_gradients/Illustris_L75n1820FP_Gradients_publish.hdf5', redshifts = np.arange(0,9)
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

N = 5
cmap = cmr.get_sub_cmap('cmr.copper', 0.3, 0.8, N=N)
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

    if index == 0:
        observations.plot_8(ax)
    elif index == 1:
        observations.plot_9(ax)
    elif index == 2:
        observations.plot_10(ax)
    elif index == 3:
        observations.plot_11(ax)
    
    mean_TNG, std_up_TNG, std_down_TNG, count_TNG = modified_summary(grad_TNG  , mass_TNG  , m_center, dm)
    mean_EAG, std_up_EAG, std_down_EAG, count_EAG = modified_summary(grad_EAGLE, mass_EAGLE, m_center, dm)
    mean_SIM, std_up_SIM, std_down_SIM, count_SIM = modified_summary(grad_SIMBA, mass_SIMBA, m_center, dm)
    mean_ILL, std_up_ILL, std_down_ILL, count_ILL = modified_summary(grad_ILL  , mass_ILL  , m_center, dm)

    x = mean_TNG[~np.isnan(mean_TNG)]
    n = count_TNG[~np.isnan(mean_TNG)]
    if len(x) > 0:
        params, cov = np.polyfit(np.arange(0,len(x)),x,1, w=n, cov=True)
        reg, inter = params[0], params[1]
        uncertain  = np.sqrt(cov[0,0])
        print(f'\tTNG: {reg:0.3f} +/- {uncertain:0.3f}')
    x = mean_EAG[~np.isnan(mean_EAG)]
    n = count_EAG[~np.isnan(mean_EAG)]
    if len(x) > 0:
        params, cov = np.polyfit(np.arange(0,len(x)),x,1, w=n, cov=True)
        reg, inter = params[0], params[1]
        uncertain  = np.sqrt(cov[0,0])
        print(f'\tEAGLE: {reg:0.3f} +/- {uncertain:0.3f}')
    x = mean_SIM[~np.isnan(mean_SIM)]
    n = count_SIM[~np.isnan(mean_SIM)]
    if len(x) > 0:
        params, cov = np.polyfit(np.arange(0,len(x)),x,1, w=n, cov=True)
        reg, inter = params[0], params[1]
        uncertain  = np.sqrt(cov[0,0])
        print(f'\tSIMBA: {reg:0.3f} +/- {uncertain:0.3f}')
    x = mean_ILL[~np.isnan(mean_ILL)]
    n = count_ILL[~np.isnan(mean_ILL)]
    if len(x) > 0:
        params, cov = np.polyfit(np.arange(0,len(x)),x,1, w=n, cov=True)
        reg, inter = params[0], params[1]
        uncertain  = np.sqrt(cov[0,0])
        print(f'\tIllustris: {reg:0.3f} +/- {uncertain:0.3f}')

    uppers  = [std_up_TNG, std_up_EAG, std_up_SIM, std_up_ILL]
    lowers  = [std_down_TNG, std_down_EAG, std_down_SIM, std_down_ILL]
    medians = [mean_TNG, mean_EAG, mean_SIM, mean_ILL]

    highs   = np.nanmax(uppers, axis=0)
    lows    = np.nanmin(lowers, axis=0)
    medians = np.nanmedian(medians, axis=0)

    # ax.fill_between(np.arange(0,len(highs)), highs, lows, color=color, alpha=0.5)
    # ax.plot(np.arange(0,len(highs)), highs, color='k', lw=1)
    # ax.plot(np.arange(0,len(highs)), lows , color='k', lw=1)

    x = np.arange(0,len(medians))
    # reg, inter = np.polyfit(x[~np.isnan(medians)], medians[~np.isnan(medians)], 1)
    # line, = ax.plot(x, slopes[index]*x + -0.05, color='k', ls='--', lw=2.5, alpha=0.8, zorder=1e9)
    # for i in range(5):
    #     y = -0.01*i * x - 0.05
    #     ax.plot(x, y, alpha=0.5, color='k', zorder=-1)
    # ax.plot(x, medians, color='k', lw=1)
    # line.set_path_effects([path_effects.withStroke(linewidth=4, foreground='gray'),
                           # path_effects.Normal()])

    ax.axhline(0, color='k', linestyle=':', lw=2.5, alpha=0.5)

    ax.text(0.95,0.85,label[index],transform=ax.transAxes, ha='right', color='k')
    # ax.text(0.95,0.75,r'$%0.3f~{\rm dex/kpc/}\Delta z$' %slopes[index], transform=ax.transAxes, ha='right')

    print(f'./figure3_npy_data/{m_center:0.1f}/EAGLE/median_grad.npy')
    
    np.save(f'./figure3_npy_data/{m_center:0.1f}/EAGLE/median_grad.npy', mean_EAG)
    np.save(f'./figure3_npy_data/{m_center:0.1f}/EAGLE/16th_percentile_grad.npy', std_down_EAG)
    np.save(f'./figure3_npy_data/{m_center:0.1f}/EAGLE/84th_percentile_grad.npy', std_up_EAG)
    
    np.save(f'./figure3_npy_data/{m_center:0.1f}/Illustris/median_grad.npy', mean_ILL)
    np.save(f'./figure3_npy_data/{m_center:0.1f}/Illustris/16th_percentile_grad.npy', std_down_ILL)
    np.save(f'./figure3_npy_data/{m_center:0.1f}/Illustris/84th_percentile_grad.npy', std_up_ILL)
    
    np.save(f'./figure3_npy_data/{m_center:0.1f}/TNG/median_grad.npy', mean_TNG)
    np.save(f'./figure3_npy_data/{m_center:0.1f}/TNG/16th_percentile_grad.npy', std_down_TNG)
    np.save(f'./figure3_npy_data/{m_center:0.1f}/TNG/84th_percentile_grad.npy', std_up_TNG)
    
    np.save(f'./figure3_npy_data/{m_center:0.1f}/SIMBA/median_grad.npy', mean_SIM)
    np.save(f'./figure3_npy_data/{m_center:0.1f}/SIMBA/16th_percentile_grad.npy', std_down_SIM)
    np.save(f'./figure3_npy_data/{m_center:0.1f}/SIMBA/84th_percentile_grad.npy', std_up_SIM)
    
    if len(mean_EAG) > 0:
        err_bar(ax, mean_EAG, std_down_EAG, std_up_EAG, col[0], ls=':', shift=0.04)
    if len(mean_ILL) > 0:
        err_bar(ax, mean_ILL, std_down_ILL, std_up_ILL, col[1], ls='-', shift=-0.08)
    if len(mean_TNG) > 0:
        err_bar(ax, mean_TNG, std_down_TNG, std_up_TNG, col[2], ls='--',shift=0.08)
    if len(mean_SIM) > 0:
        err_bar(ax, mean_SIM, std_down_SIM, std_up_SIM, col[3], ls='-.',shift=0.04)

    if index == 3:
        gray_patch = Line2D(
            [0], [0],
            marker='s', color='gray', linestyle='None',
            markerfacecolor='white',
            markeredgecolor='gray',
            markersize=4, label=r'${\rm Observations}$', alpha=1
        )
        line_styles = [
            ':','-','--','-.'
        ]
        handles = [gray_patch] + [Line2D([0], [0], linestyle=style, color=col[i], lw=2.5) for i, style in enumerate(line_styles)]
        labels  = [r'${\rm Observations}$',r'${\rm EAGLE}$', r'${\rm Illustris}$', r'${\rm TNG}$', r'${\rm SIMBA}$']

        leg = ax.legend(handles=handles, labels=labels, frameon=False,labelspacing=0.05,
                        handletextpad=0.5, handlelength=2.25, loc='lower left', fontsize=14)
        
        for i, text in enumerate(leg.get_texts()):
            if i == 0:
                text.set_color('gray')
            else:
                text.set_color(col[i-1])

xmin, xmax = ax.get_xlim()
ax.set_xlim(xmax, xmin)
ax.set_ylim(-0.59,0.399)

for ax in [axs[0],axs[2]]:
    ax.set_ylabel(r'${\rm Gradient~[dex/kpc]}$')
for ax in [axs[2], axs[3]]:
    ax.set_xlabel(r'${\rm Redshift}$')


Venturi_redshifts = np.array([
7.899082568807339 ,
7.862385321100917 ,
7.1192660550458715,
6.3577981651376145,
])
    
Venturi_gradients = np.array([
-0.04925812662815737,
0.14005738664250372,
-0.029184128062823445,
-0.028870766791256275,
])

Venturi_upp_err = np.array([
0.08078302563521716,
0.30137425907048726,
0.09098048099067452,
0.0007588628383733975,
])

Venturi_down_err = np.array([
-0.1694265111186622,
-0.019613395250500376,
-0.1493487371163213,
-0.058500396420885836,
])


Venturi_up   = Venturi_upp_err   - Venturi_gradients
Venturi_down = Venturi_gradients - Venturi_down_err
    

axs[0].errorbar(Venturi_redshifts[:-1],Venturi_gradients[:-1], yerr=(Venturi_down[:-1], Venturi_up[:-1]), ls='None',
                capsize=3, color='gray', marker='s', mfc='white', ms=4,
                alpha=0.33, zorder=-1, rasterized=True)

axs[1].errorbar([Venturi_redshifts[-1]],[Venturi_gradients[-1]], yerr=([Venturi_down[-1]],[Venturi_up[-1]]), ls='None',
                capsize=3, color='gray', marker='s', mfc='white', ms=4,
                alpha=0.33, zorder=-1, rasterized=True)
    
axs[2].scatter([6.9],[-0.1],marker='s', color='gray', facecolor='none',
               alpha=0.33, zorder=-1, s=16, label=r'${\rm Arribas\!+\!(2024)}$')

    
plt.tight_layout()
print('Saving Plot...')

plt.savefig(f'Figure3.pdf', bbox_inches='tight')
