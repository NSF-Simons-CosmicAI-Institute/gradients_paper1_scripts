import matplotlib as mpl
mpl.use('agg')
import numpy as np
import matplotlib.pyplot as plt
import h5py
import cmasher as cmr

import matplotlib.patheffects as path_effects
from matplotlib.lines import Line2D
from gradients_functions import *

from scipy.stats import pearsonr

print('Getting Data...')
print('\tTNG')
grad_TNG, mass_TNG, SFRs_TNG, RSHM_TNG, RSFR_TNG, Z_TNG = get_info( 
    'IllustrisTNG_L35n2160TNG_Gradients_publish.hdf5', redshifts = np.arange(0,9)
)
print('\tEAGLE')
grad_EAGLE, mass_EAGLE, SFRs_EAGLE, RSHM_EAGLE, RSFR_EAGLE, Z_EAGLE = get_info( 
    'Eagle_L68n1504FP_Gradients_publish.hdf5', redshifts = np.arange(0,9)
)
print('\tSIMBA')
grad_SIMBA, mass_SIMBA, SFRs_SIMBA, RSHM_SIMBA, RSFR_SIMBA, Z_SIMBA = get_info( 
    'Simba_L50n512FP_Gradients_publish.hdf5', redshifts = np.arange(0,9)
)
print('\tIllustris')
grad_ILL, mass_ILL, SFRs_ILL, RSHM_ILL, RSFR_ILL, Z_ILL = get_info( 
    'Illustris_L75n1820FP_Gradients_publish.hdf5', redshifts = np.arange(0,9)
)

def plot_main( ax, x,y,y_down,y_up,color,marker ):
    
    ax.errorbar( x, y, yerr=(y-y_down,y_up-y), capsize=4, color=color, marker=marker, linestyle='none' )

def pr(all_grad, all_mass, m_center, dm, name):
    print('\t%s' %name)
    zs = np.arange(0,9)
    combined_zs = []
    combined_gs = []

    for index, these_gradients in enumerate(all_grad):    
        these_masses    = np.array(all_mass[index])
        these_gradients = np.array(these_gradients)
        
        mass_mask = (these_masses > m_center - dm/2) & (these_masses < m_center + dm/2) & ~np.isnan(these_gradients)
        
        these_gradients = these_gradients[mass_mask]
        
        these_zs = np.ones(len(these_gradients)) * index
        
        if sum(~np.isnan(these_gradients)) > 10:        
            combined_gs.extend(these_gradients)
            combined_zs.extend(these_zs)
    
    if len(combined_gs) > 0:
        corr, _ = pearsonr(combined_zs, combined_gs)
        # print(f'\t\tPearson: {corr:0.3f}')

        params, cov = np.polyfit(combined_zs,combined_gs,1, cov=True)
        reg, inter = params[0], params[1]
        uncertain  = np.sqrt(cov[0,0])
        print(f'\t\tSlope: {reg:0.3f} +/- {uncertain:0.3f}')
    
def pr_size(all_grad, all_mass, all_size, m_center, dm, name):
    print('\t%s' %name)
    zs = np.arange(0,9)
    combined_zs = []
    combined_gs = []

    for index, these_gradients in enumerate(all_grad):
        these_sizes     = np.array(all_size[index])
        these_masses    = np.array(all_mass[index])
        these_gradients = np.array(these_gradients)
        
        mass_mask = (these_masses > m_center - dm/2) & (these_masses < m_center + dm/2) & ~np.isnan(these_gradients)
        
        these_gradients = these_gradients[mass_mask]
        these_sizes     = these_sizes[mass_mask]
        
        these_gradients /= these_sizes
        
        these_zs = np.ones(len(these_gradients)) * index
        
        if sum(~np.isnan(these_gradients)) > 10:        
            combined_gs.extend(these_gradients)
            combined_zs.extend(these_zs)
        
    if len(combined_gs) > 0:
        corr, _ = pearsonr(combined_zs, combined_gs)
        # print(f'\t\tPearson: {corr:0.3f}')

        params, cov = np.polyfit(combined_zs,combined_gs,1, cov=True)
        reg, inter = params[0], params[1]
        uncertain  = np.sqrt(cov[0,0])
        print(f'\t\tSlope: {reg:0.3f} +/- {uncertain:0.3f}')
    
# start = 8.5
# end   = 12.0
# dm    = 1.0

start = 10.0
end   = 12.0
dm    = 4.0

centers = np.arange(start, end, dm)

for index, m_center in enumerate(centers):
    print(m_center)

    pr(grad_TNG  , mass_TNG  , m_center, dm, 'TNG')
    pr(grad_EAGLE, mass_EAGLE, m_center, dm, 'EAGLE')
    pr(grad_SIMBA, mass_SIMBA, m_center, dm, 'SIMBA')
    pr(grad_ILL  , mass_ILL  , m_center, dm, 'Illustris')
    
# print('\n\nNormalized\n\n')
    
# for index, m_center in enumerate(centers):
#     print(m_center, '+/-', dm/2)

#     pr_size(grad_TNG  , mass_TNG  , RSFR_TNG  , m_center, dm, 'TNG')
#     pr_size(grad_EAGLE, mass_EAGLE, RSFR_EAGLE, m_center, dm, 'EAGLE')
#     pr_size(grad_SIMBA, mass_SIMBA, RSFR_SIMBA, m_center, dm, 'SIMBA')
#     pr_size(grad_ILL  , mass_ILL  , RSFR_ILL  , m_center, dm, 'Illustris')
