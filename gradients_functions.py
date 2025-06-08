import matplotlib as mpl
mpl.use('agg')
import numpy as np
import h5py
import matplotlib.pyplot as plt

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
mpl.rcParams['xtick.major.size'] = 7.5*1.5
mpl.rcParams['ytick.major.size'] = 7.5*1.5
mpl.rcParams['xtick.minor.size'] = 3.5*1.5
mpl.rcParams['ytick.minor.size'] = 3.5*1.5
mpl.rcParams['xtick.top'] = True
mpl.rcParams['ytick.right'] = True   

mpl.rcParams['text.usetex']        = True
# mpl.rcParams['text.latex.unicode'] = True
mpl.rcParams['font.family']        = 'serif'
mpl.rc('font',**{'family':'sans-serif','serif':['Times New Roman'],'size':15})
mpl.rc('text', usetex=True)

def value(hdf5_value):
    return float(np.array(hdf5_value))

def get_info( file, redshifts=np.arange(0,9), FIRE=False, suite='high_redshift', return_z=True ):
    all_grad = []
    all_mass = []
    all_SFRs = []
    all_RSHM = []
    all_RSFR = []
    all_z    = []

    with h5py.File(file,'r') as f:

        for z in redshifts:
            
            if FIRE:
                this_suite    = f[ suite ]
                this_redshift = this_suite[ 'z=%s' %z ]
            else:
                this_redshift = f['z=%s'%z]

            these_gradients_SF = []
            these_masses       = []
            these_SFR          = []
            these_RSHM         = []
            these_RSFR         = []
            these_z            = []

            for subhalo in this_redshift:
                these_gradients_SF.append( value(this_redshift[subhalo]['StarFormingRegion']) )
                # these_gradients_SF.append( value(this_redshift[subhalo]['ObservationalEquiv']) )
                these_masses.append( value(this_redshift[subhalo]['StellarMass']) )
                these_SFR.append( value(this_redshift[subhalo]['StarFormationRate']) )
                these_RSHM.append( value(this_redshift[subhalo]['StellarHalfMassRad']) )
                these_RSFR.append( value(this_redshift[subhalo]['SFRHalfMassRad']) )
                these_z.append( float(z) )

            all_grad.append( these_gradients_SF )
            all_mass.append( these_masses       )
            all_SFRs.append( these_SFR          )
            all_RSHM.append( these_RSHM         )
            all_RSFR.append( these_RSFR         )
            all_z   .append( these_z            )
        
    if return_z:
        return all_grad, all_mass, all_SFRs, all_RSHM, all_RSFR, all_z
    else:
        return all_grad, all_mass, all_SFRs, all_RSHM, all_RSFR

def combine(grad, zs, FIRE=False):
    gret, zret = [], []
    for index, l in enumerate(grad):
        if len(l) > 5 or FIRE:
            l = np.array(l)
            z = np.array(zs[index])
            mask = ~np.isnan(l)
            gret.extend(list(l[mask]))
            zret.extend(list(z[mask]))
    
    gret, zret = np.array(gret), np.array(zret)
    slope, intercept = np.polyfit(zret, gret, 1)
    print(slope)
    
    if FIRE:
        print( sum(gret > -0.1) / len(gret) )
    
def get_info_SPICE():
    dir_ = './SPICE_incomplete'
    zs   = np.arange(5,11,1)
    smooth_container = []
    smooth_zs        = []
    bursty_container = []
    bursty_zs        = []
    for redshift in zs:
        smooth = np.load(f'{dir_}/smooth_z={redshift}_gradients.npy')
        bursty = np.load(f'{dir_}/bursty_z={redshift}_gradients.npy')
        
        smooth = smooth[~np.isnan(smooth)]
        bursty = bursty[~np.isnan(bursty)]
        
        smooth_container.extend(smooth)
        smooth_zs       .extend(np.ones(len(smooth))*redshift)
        bursty_container.extend(bursty)
        bursty_zs       .extend(np.ones(len(bursty))*redshift)
        
    return smooth_container, smooth_zs, bursty_container, bursty_zs
    
def summary(all_grad, ci=True, FIRE=False):
    
    means     = np.zeros( len(all_grad) ) * np.nan
    stds_up   = np.zeros( len(all_grad) ) * np.nan
    stds_down = np.zeros( len(all_grad) ) * np.nan
    counts    = np.zeros( len(all_grad) ) * np.nan

    for index, these_gradients in enumerate(all_grad):

        mask = ~np.isnan( these_gradients )

        if FIRE:
            means    [index] = np.nanmedian( these_gradients )
            stds_up  [index] = np.nanpercentile( these_gradients, 84 )
            stds_down[index] = np.nanpercentile( these_gradients, 16 )
            counts   [index] = sum(mask)
        elif (sum(mask) >= 10):
            means    [index] = np.nanmedian( these_gradients )
            stds_up  [index] = np.nanpercentile( these_gradients, 84 )
            stds_down[index] = np.nanpercentile( these_gradients, 16 )
            counts   [index] = sum(mask)
    
    return np.array(means), np.array(stds_up), np.array(stds_down), np.array(counts)

def plot_main( ax, x,y,y_down,y_up,color,marker ):
    
    ax.errorbar( x, y, yerr=(y-y_down,y_up-y), capsize=3, color=color, marker=marker, linestyle='none', markeredgecolor='k',
                 markersize=8, capthick=1.5, elinewidth=1.5, zorder=100)
    
    ax.errorbar( x, y, yerr=(y-y_down,y_up-y), capsize=4, color='k', marker=marker, linestyle='none',
                 markersize=8, capthick=3, elinewidth=3, zorder=99)

def plot_errorbar(ax,x,y,y_down,y_up,x_left,x_right,color='g',marker='+'):
    
    ax.errorbar( x, y, yerr=(y-y_down, y_up-y), xerr=(x-x_right, x_left-x),
                  marker=marker, color=color, ls='none', markersize=15, capsize=6 )

def plot_errorbar_space(ax,x,y,y_down,y_up,offset=0,color='g'):

    ax.errorbar( x[offset::4], y[offset::4], yerr=(y[offset::4]-y_down[offset::4], y_up[offset::4]-y[offset::4]),
                  marker='d', color=color, ls='none', alpha=0.75 )

def plot_fill_between(ax,x,y,y_down,y_up,color='r'):
    
    ax.plot( x, y, color=color )
    ax.fill_between( x, y_up, y_down, color=color, alpha=0.25 )
    
def plot_all_points( ax, zs, all_y, marker='^', color='r', size=10 ):
    
    for index, z in enumerate(zs):
        y = all_y[index]
        x = np.ones( len(y) ) * z
        
        ax.scatter( x, y, marker=marker, color=color, s=size )

def add_to(x, y, x_add, y_add):
    ## x -> holder
    ## x_add -> vals to add
    
    for index, x_val in enumerate(x_add):
        this_y = np.array(y_add[index])
        this_y = this_y[~np.isnan(this_y)]
        this_x = np.ones( len(this_y) ) * x_val
        
        x += list(this_x)
        y += list(this_y)
        
def get_line( x1, y1, x2, y2,
              x3, y3, x4, y4,
              x5, y5 ):
    
    combined_x = []
    combined_y = []
    
    add_to(combined_x, combined_y, x1, y1)
    add_to(combined_x, combined_y, x2, y2)
    add_to(combined_x, combined_y, x3, y3)
    add_to(combined_x, combined_y, x4, y4)
    add_to(combined_x, combined_y, x5, y5)
    
    combined_x = np.array(combined_x)
    combined_y = np.array(combined_y)
    
    return np.polyfit( combined_x, combined_y, 1 )

def get_line_F( x1, y1, x2, y2):
                # x3, y3 ):
              # x5, y5 ):
    
    combined_x = []
    combined_y = []
    
    add_to(combined_x, combined_y, x1, y1)
    add_to(combined_x, combined_y, x2, y2)
    # add_to(combined_x, combined_y, x3, y3)
    # add_to(combined_x, combined_y, x4, y4)
    # add_to(combined_x, combined_y, x5, y5)
    
    combined_x = np.array(combined_x)
    combined_y = np.array(combined_y)
    
    return np.polyfit( combined_x, combined_y, 1 )

def plot_SPICE_data(ax,b_col,s_col,which='both',verbose=False):
    dir_ = './SPICE_incomplete'
    zs   = np.arange(5,11,1)
    smooth_container = []
    bursty_container = []
    for redshift in zs:
        smooth = np.load(f'{dir_}/smooth_z={redshift}_gradients.npy')
        bursty = np.load(f'{dir_}/bursty_z={redshift}_gradients.npy')
        
        if verbose:
            print(np.nanmedian(bursty), np.nanpercentile(bursty,16), np.nanpercentile(bursty,84))
            print(np.nanmedian(smooth), np.nanpercentile(smooth,16), np.nanpercentile(smooth,84))
        
        bursty_median = np.nanmedian(bursty)
        bursty_low = np.nanpercentile(bursty, 16)
        bursty_high = np.nanpercentile(bursty, 84)
        
        smooth_median = np.nanmedian(smooth)
        smooth_low = np.nanpercentile(smooth, 16)
        smooth_high = np.nanpercentile(smooth, 84)
        
        if verbose:
            print(f'Redshift {redshift}')
            print(f'\tN Bursty: {sum(~np.isnan(bursty))}')
            print(f'\tN Smooth: {sum(~np.isnan(smooth))}')
        
        smooth_container.append(smooth[~np.isnan(smooth)])
        bursty_container.append(bursty[~np.isnan(bursty)])
        
        bursty_yerr = [[bursty_median - bursty_low], [bursty_high - bursty_median]]
        smooth_yerr = [[smooth_median - smooth_low], [smooth_high - smooth_median]]
        
        if which != 'neither':
            if which == 'both':
                ax.errorbar(redshift-0.05, bursty_median, yerr=bursty_yerr, color=b_col,
                            marker='*', capsize=3, markeredgecolor='k', markersize=8, capthick=1.5,
                            elinewidth=1.5, zorder=100)
                ax.errorbar(redshift-0.05, bursty_median, yerr=bursty_yerr, color='k',
                            marker='*', capsize=4, markeredgecolor='k', markersize=8, capthick=3,
                            elinewidth=3, zorder=99)
                
                ax.errorbar(redshift+0.05, smooth_median, yerr=smooth_yerr, color=s_col,
                            marker='s', capsize=3, markeredgecolor='k',markersize=8, capthick=1.5,
                            elinewidth=1.5, zorder=100)
                ax.errorbar(redshift+0.05, smooth_median, yerr=smooth_yerr, color='k',
                            marker='s', capsize=4, markeredgecolor='k',markersize=8, capthick=3,
                            elinewidth=3, zorder=99)
                
            elif which == 'bursty':
                ax.errorbar(redshift-0.05, bursty_median, yerr=bursty_yerr, color=b_col,
                            marker='*', capsize=3, markeredgecolor='k', markersize=8, capthick=1.5,
                            elinewidth=1.5, zorder=100)
                ax.errorbar(redshift-0.05, bursty_median, yerr=bursty_yerr, color='k',
                            marker='*', capsize=4, markeredgecolor='k', markersize=8, capthick=3,
                            elinewidth=3, zorder=99)
            elif which == 'smooth':
                ax.errorbar(redshift+0.05, smooth_median, yerr=smooth_yerr, color=s_col,
                            marker='s', capsize=3, markeredgecolor='k', markersize=8, capthick=1.5,
                            elinewidth=1.5, zorder=100)
                ax.errorbar(redshift+0.05, smooth_median, yerr=smooth_yerr, color='k',
                            marker='s', capsize=4, markeredgecolor='k',markersize=8, capthick=3,
                            elinewidth=3, zorder=99)
    return smooth_container, bursty_container
