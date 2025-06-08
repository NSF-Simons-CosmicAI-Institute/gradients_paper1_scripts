import numpy as np
import matplotlib.pyplot as plt

############## RAW ##############
Venturi_2024_data = np.array([
(7.899082568807339 , -0.04925812662815737),
(7.862385321100917 , 0.14005738664250372),
(7.1192660550458715, -0.029184128062823445),
(6.3577981651376145, -0.028870766791256275),
])

Venturi_2024_upp_err = np.array([
(7.899082568807339, 0.08078302563521716),
(7.862385321100917, 0.30137425907048726),
(7.1192660550458715, 0.09098048099067452),
(6.3577981651376145, 0.0007588628383733975),
])

Venturi_2024_down_err = np.array([
(7.908256880733945, -0.1694265111186622),
(7.862385321100917, -0.019613395250500376),
(7.1192660550458715, -0.1493487371163213),
(6.3577981651376145, -0.058500396420885836),
])

Vallini_2024_data = np.array([
(7.055045871559633, -0.0291577000037756),
(6.853211009174312, -0.05870427001925488),
(6.807339449541285, -0.04880884962434412),
(6.752293577981652, 0.002242609582058963),
(6.752293577981652, -0.03890965379242661),
])

Vallini_2024_upp_err = np.array([
(7.064220183486238, 0.03009778381847683),
(6.853211009174312, 0.020308075659757507),
(6.807339449541285, 0.04008003926454473),
(6.752293577981652, 0.030226148676709197),
(6.752293577981652, 0.059855778306338814),
])

Vallini_2024_down_err = np.array([
(7.064220183486238, -0.09006682523502113),
(6.853211009174312, -0.1393627062332467),
(6.807339449541285, -0.13934382904821246),
(6.752293577981652, -0.029033110582550092),
(6.752293577981652, -0.13932117642617153),
])

t14_grad = [
    0.20, 0.12, 0.55, 0.51, 0.48, 0.54, 0.10, 0.36, 0.20, 0.23
]
t14_uncert = [
    (0.22, -0.34), (0.13,-0.14), (0.30,-0.65), (0.19,-0.34), (0.44,-0.33), (0.34,-1.36),
    (0.40, -0.26), (0.25, -0.52), (0.29,-0.28), (0.19,-0.24)
]
t14_zs = [
    3.2119, 3.4714, 3.7967, 3.6239, 3.6872, 3.7090, 3.5989,
    3.4733, 3.2928, 3.0675
]

Troncoso_2014_data = np.array(list(zip(t14_zs, t14_grad)))
Troncoso_2014_upp_err = np.array(list(zip(t14_zs, [e[0]+t14_grad[i] for i, e in enumerate(t14_uncert)])))
Troncoso_2014_down_err = np.array(list(zip(t14_zs, [e[1]+t14_grad[i] for i, e in enumerate(t14_uncert)])))

Arribas_2023_data = np.array([
(6.914196335468494, -0.10122448979591847)
])

Wang_2022_data = np.array([
(3.0790257708923, 0.1648979591836734)
])

Wang_2022_up_err = np.array([
(3.0795471473260854, 0.1877551020408163)
])

Wang_2022_down_err = np.array([
(3.0785043944585153, 0.14204081632653054)
])

second_column_table2 = np.array([
    0.012, -0.011, -0.011, -0.006, 0.019, -0.007, 0.025, 0.001, 0.063, 0.024,
    0.060, 0.005, 0.036, 0.002, 0.051, 0.006, 0.011, 0.002, -0.005, 0.031,
    0.008, 0.051, 0.029, 0.009, -0.019, 0.012, -0.014, 0.011
])

plus_minus_second_column_table2 = np.array([
    0.014, 0.012, 0.016, 0.013, 0.012, 0.015, 0.013, 0.020, 0.012, 0.014,
    0.084, 0.010, 0.012, 0.048, 0.012, 0.105, 0.039, 0.010, 0.012, 0.033,
    0.006, 0.018, 0.023, 0.015, 0.018, 0.038, 0.019, 0.021
])

fourth_column_table1 = np.array([
    2.383, 2.383, 2.014, 2.518, 1.393, 2.2425, 1.2645, 2.0146, 2.4881, 1.6523,
    1.4951, 1.4967, 2.071, 1.4291, 1.3275, 1.2386, 1.4317, 1.4199, 1.4286,
    1.4285, 1.485, 2.0665, 2.3014, 1.2694, 1.4286, 1.3975, 1.2282, 1.2282
])

Curti_2020_data = np.array(list(zip(fourth_column_table1, second_column_table2)))

Curti_2020_up_err   = np.array(list(zip(fourth_column_table1, second_column_table2+plus_minus_second_column_table2)))
Curti_2020_down_err = np.array(list(zip(fourth_column_table1, second_column_table2-plus_minus_second_column_table2)))

Curti_2020_mass = np.array([
    10.18, 9.50, 9.28, 9.40, 8.95, 10.19, 9.90, 9.39, 9.47, 9.83,
    8.84, 9.66, 9.58, 9.61, 9.24, 9.36, 9.40, 10.38, 9.83, 8.41,
    9.76, 9.67, 9.83, 9.01, 10.11, 8.58, 9.97, 9.37
])

Wang_2017_grads = np.array([
    0.06,-0.13,0.04 ,0.04 ,-0.07,-0.19,0.08 ,-0.40,0.02 ,-0.21, 0.122, 0.111
])
Wang_2017_zs = np.array([
    2.28,1.89,1.50,1.25,1.49,1.68,1.68 ,2.31,1.48 ,1.27, 1.96, 1.65
])

Wang_2017_uncert = np.array([
    0.04, 0.03, 0.02, 0.02, 0.02, 0.06, 0.02, 0.07, 0.01, 0.03, 0.008, 0.017
])

Wang_2017_data     = np.array(list(zip(Wang_2017_zs, Wang_2017_grads)))
Wang_2017_up_err   = np.array(list(zip(Wang_2017_zs, Wang_2017_grads + Wang_2017_uncert)))
Wang_2017_down_err = np.array(list(zip(Wang_2017_zs, Wang_2017_grads - Wang_2017_uncert)))

Jones_2013_15_grads = np.array([
    -0.06, 0.08, -0.28, -0.25, -0.05
])

Jones_2013_15_zs = np.array([
    2.21, 2.20, 2.38, 2.00, 1.855
])

Jones_2013_15_uncert = np.array([
    0.04, 0.03, 0.05, 0.06, 0.05
])

Jones_2013_15_data     = np.array(list(zip(Jones_2013_15_zs, Jones_2013_15_grads)))
Jones_2013_15_up_err   = np.array(list(zip(Jones_2013_15_zs, Jones_2013_15_grads + Jones_2013_15_uncert)))
Jones_2013_15_down_err = np.array(list(zip(Jones_2013_15_zs, Jones_2013_15_grads - Jones_2013_15_uncert)))

Leethochawalit_2016_grads = np.array([
    -0.07, -0.04, 0.11, -0.01, -0.13, -0.01, -0.15, 0.02, -0.10, -0.01, 0.03
])

Leethochawalit_2016_zs = np.array([
    1.41, 2.16, 2.09, 2.30, 2.30, 2.03, 1.43, 1.49, 2.22, 2.54, 2.13
])

Leethochawalit_2016_uncert = np.array([
    0.02, 0.01, 0.03, 0.01, 0.18, 0.01, 0.05, 0.01, 0.02, 0.01, 0.01
])

Leethochawalit_2016_data     = np.array(list(zip(Leethochawalit_2016_zs, Leethochawalit_2016_grads)))
Leethochawalit_2016_up_err   = np.array(list(zip(Leethochawalit_2016_zs, Leethochawalit_2016_grads + Leethochawalit_2016_uncert)))
Leethochawalit_2016_down_err = np.array(list(zip(Leethochawalit_2016_zs, Leethochawalit_2016_grads - Leethochawalit_2016_uncert)))

Swinbank_2012_grads = np.array([
    -0.037, -0.019, 0.006, -0.027, -0.031, -0.087, -0.024
])

Swinbank_2012_zs = np.array([
    0.8425, 1.455, 1.4608, 1.4625, 1.4471, 1.4858, 2.2418
])

Swinbank_2012_uncert_up = np.array([
    0.03, 0.019, 0.017, 0.010, 0.016, 0.032, 0.012
])

Swinbank_2012_uncert_down = np.array([
    0.058, 0.040, 0.004, 0.018, 0.014, 0.006, 0.012
])

Swinbank_2012_data     = np.array(list(zip(Swinbank_2012_zs, Swinbank_2012_grads)))
Swinbank_2012_up_err   = np.array(list(zip(Swinbank_2012_zs, Swinbank_2012_grads + Swinbank_2012_uncert_up)))
Swinbank_2012_down_err = np.array(list(zip(Swinbank_2012_zs, Swinbank_2012_grads - Swinbank_2012_uncert_down)))

Rupke_2010_grads = np.array([
    -0.1246, -0.0410, -0.0471, -0.031, -0.075, -0.0237, -0.0239, -0.0613, -0.0413, -0.0310
])

Rupke_2010_zs = np.zeros(len(Rupke_2010_grads))

Rupke_2010_data = np.array(list(zip(Rupke_2010_zs, Rupke_2010_grads)))

Carton_2018_grads = np.array([
    -0.0316, 0.0020, -0.1328, -0.0576, -0.1238, -0.2615, -0.0225, 0.1194,
    -0.0135, -0.0369, -0.1158, 0.0365, 0.0120, -0.0031, 0.0294, 0.0372,
    0.0103, -0.0258, 0.0020, -0.0808, -0.0367, -0.1884, 0.0341, 0.0192,
    0.1253, -0.1545, -0.0364, -0.0106, -0.0412, 0.0394, -0.0994, -0.1679,
    -0.0474, -0.0847, -0.0907, 0.1353, -0.0466, -0.0752, -0.0771, 0.0825,
    -0.1011, -0.0098, -0.2565, -0.0772, -0.1170, -0.0854, -0.1426, 0.2284,
    0.0632, -0.0816, -0.1061, -0.0232, 0.1249, 0.1191, -0.0491, -0.1077,
    -0.0236, -0.0748, 0.0471, -0.0959, -0.0252, -0.0438, -0.2471, -0.0295,
    0.1383, 0.1807, 0.2406, -0.1438, -0.1881, -0.1777, 0.1523, 0.0157,
    -0.0288, -0.1312, -0.0654, -0.0715, 0.0387, -0.0020, 0.0132, -0.0383,
    0.0836, -0.0668, -0.0648, -0.2087
])

Carton_2018_zs = np.array([
    0.5637, 0.4223, 0.4637, 0.5772, 0.5638, 0.5779, 0.6701, 0.4647,
    0.5641, 0.2249, 0.3179, 0.5644, 0.2202, 0.3807, 0.3822, 0.7223,
    0.3722, 0.6221, 0.4193, 0.6218, 0.7651, 0.6197, 0.2753, 0.7652,
    0.8441, 0.2758, 0.2139, 0.1515, 0.2271, 0.4355, 0.6650, 0.4582,
    0.6666, 0.2182, 0.2756, 0.7372, 0.3474, 0.5743, 0.2265, 0.7364,
    0.7676, 0.2167, 0.7363, 0.7375, 0.6190, 0.7344, 0.2146, 0.2132,
    0.6672, 0.3233, 0.6051, 0.3103, 0.1131, 0.5250, 0.3106, 0.3303,
    0.2466, 0.5607, 0.3995, 0.2801, 0.3428, 0.6788, 0.2879, 0.2880,
    0.3878, 0.6709, 0.1165, 0.7359, 0.2147, 0.3340, 0.0771, 0.6102,
    0.2475, 0.1292, 0.4159, 0.3583, 0.5229, 0.3363, 0.2136, 0.5768,
    0.1309, 0.7357, 0.2141, 0.2322
])

Carton_2018_uncert_down = np.array([
    -0.0021, -0.0060, -0.0068, -0.0141, -0.0095, -0.0277, -0.1404, -0.0084,
    -0.0780, -0.0357, -0.1323, -0.0192, -0.0238, -0.0039, -0.2035, -0.0254,
    -0.0583, -0.0032, -0.0026, -0.0132, -0.0027, -0.0100, -0.0169, -0.0075,
    -0.0701, -0.0956, -0.0009, -0.0022, -0.0051, -0.0082, -0.0022, -0.0253,
    -0.0034, -0.0075, -0.0121, -0.0250, -0.0042, -0.0070, -0.0230, -0.0353,
    -0.0154, -0.0281, -0.0286, -0.0277, -0.0475, -0.0397, -0.0962, -0.0485,
    -0.0248, -0.1593, -0.0371, -0.1091, -0.2360, -0.1561, -0.0105, -0.1226,
    -0.0211, -0.0174, -0.0206, -0.1107, -0.0140, -0.0077, -0.0391, -0.0097,
    -0.3773, -0.0914, -0.0967, -0.0238, -0.0607, -0.0528, -0.2037, -0.0834,
    -0.0030, -0.0692, -0.1600, -0.0068, -0.2101, -0.0341, -0.0559, -0.0031,
    -0.2019, -0.1733, -0.0012, -0.0631
])


Carton_2018_uncert_up = np.array([
    0.0023, 0.0051, 0.0071, 0.0131, 0.0088, 0.0524, 0.1479, 0.0099,
    0.0323, 0.0313, 0.0636, 0.0198, 0.0239, 0.0038, 0.1748, 0.0459,
    0.0447, 0.0029, 0.0026, 0.0122, 0.0026, 0.0111, 0.0175, 0.0076,
    0.0522, 0.1301, 0.0009, 0.0021, 0.0052, 0.0091, 0.0023, 0.0265,
    0.0031, 0.0081, 0.0126, 0.0276, 0.0045, 0.0063, 0.0357, 0.1081,
    0.0145, 0.0236, 0.0366, 0.0833, 0.0379, 0.0242, 0.1501, 0.0437,
    0.0285, 0.2314, 0.0490, 0.1038, 0.1217, 0.1258, 0.0096, 0.1456,
    0.0239, 0.0144, 0.0209, 0.0489, 0.0190, 0.0059, 0.1091, 0.0097,
    0.1196, 0.0932, 0.0443, 0.0239, 0.0460, 0.0641, 0.1098, 0.0623,
    0.0029, 0.0804, 0.1974, 0.0072, 0.1706, 0.0334, 0.0600, 0.0031,
    0.1518, 0.1413, 0.0013, 0.0978
])

Carton_2018_data     = np.array(list(zip(Carton_2018_zs, Carton_2018_grads)))
Carton_2018_up_err   = np.array(list(zip(Carton_2018_zs, Carton_2018_grads + Carton_2018_uncert_up)))
Carton_2018_down_err = np.array(list(zip(Carton_2018_zs, Carton_2018_grads + Carton_2018_uncert_down)))

Grasha_2022_grads = np.array([
    -0.0252, -0.043, -0.020, -0.073, -0.016, -0.083
])

Grasha_2022_zs = np.zeros(len(Grasha_2022_grads))

Grasha_2022_uncert = np.array([
    0.0018, 0.003, 0.003, 0.008, 0.002, 0.005
])

Grasha_2022_data     = np.array(list(zip(Grasha_2022_zs, Grasha_2022_grads)))
Grasha_2022_up_err   = np.array(list(zip(Grasha_2022_zs, Grasha_2022_grads + Grasha_2022_uncert)))
Grasha_2022_down_err = np.array(list(zip(Grasha_2022_zs, Grasha_2022_grads - Grasha_2022_uncert)))

Queryrl_2012_grads = np.array([
    0.037, 0.030, 0.040, 0.0035, 0.045, 0.0046, -0.022, 0.0099, -0.078,
    -0.02, 0.019, -0.051, 0.023, -0.061, 0.098, -0.033, 0.021, 0.00041,
    0.04, -0.022, 0.0063, 0.034, -0.0073, 0.0031, -0.03, -0.0091
])

Queryrl_2012_zs = np.array([
    1.3991, 1.5302, 1.5195, 1.0395, 1.2818, 1.3339, 1.3338, 1.0487, 1.0349,
    0.9435, 1.0012, 1.0445, 0.9792, 1.2423, 1.2836, 1.0408, 1.3105, 1.2933, 
    1.2445, 1.0379, 1.3973, 1.0101, 1.0217, 1.0462, 1.4655, 1.5564
])

Queryrl_2012_uncert = np.array([
    0.026, 0.024, 0.053, 0.015, 0.026, 0.039, 0.054, 0.024, 0.023,
    0.041, 0.074, 0.055, 0.0035, 0.037, 0.11, 0.012, 0.0088, 0.02,
    0.021, 0.020, 0.012, 0.022, 0.01, 0.013, 0.013, 0.028
])

Queryrl_2012_data     = np.array(list(zip(Queryrl_2012_zs, Queryrl_2012_grads)))
Queryrl_2012_up_err   = np.array(list(zip(Queryrl_2012_zs, Queryrl_2012_grads + Queryrl_2012_uncert)))
Queryrl_2012_down_err = np.array(list(zip(Queryrl_2012_zs, Queryrl_2012_grads - Queryrl_2012_uncert)))

Forester_2021_grads = np.array([
    -0.047, -0.079, +0.005, +0.010, -0.032, -0.072, -0.033, -0.046, -0.006, -0.083,
    -0.052, -0.080, -0.002, -0.056, -0.026, -0.035, -0.050, -0.091, -0.058, +0.135
])

Forester_2021_zs = np.array([
    2.1724, 2.4078, 2.2571, 2.1082, 2.3312, 2.2107, 2.3830, 2.3871, 2.3873, 2.3873,
    2.2405, 1.4457, 2.2199, 2.1950, 2.1819, 2.1729, 2.1729, 2.4569, 2.0281, 2.4502
])

Forester_2021_uncert_up = np.array([
    0.019, 0.074, 0.023, 0.043, 0.022, 0.014, 0.010, 0.017, 0.025, 0.012,
    0.008, 0.024, 0.043, 0.019, 0.012, 0.042, 0.027, 0.079, 0.032, 0.110,
])

Forester_2021_uncert_down = np.array([
    -0.018, -0.098, -0.020, -0.043, -0.025, -0.012, -0.010, -0.021, -0.027, -0.011,
    -0.009, -0.030, -0.049, -0.018, -0.012, -0.043, -0.029, -0.087, -0.033, -0.080
])


Forester_2021_data     = np.array(list(zip(Forester_2021_zs, Forester_2021_grads)))
Forester_2021_up_err   = np.array(list(zip(Forester_2021_zs, Forester_2021_grads + Forester_2021_uncert_up)))
Forester_2021_down_err = np.array(list(zip(Forester_2021_zs, Forester_2021_grads + Forester_2021_uncert_down)))

Li_2022_grads = np.array([
    0.050, 0.003, 0.006, 0.036, 0.012, -0.041, 0.014, 0.025, -0.012, 0.037, 0.057,
    0.003, 0.014, 0.038, -0.061, -0.008, 0.041, 0.012, 0.017, 0.023, 0.022
])

Li_2022_zs = np.array([
    2.22, 2.23, 2.24, 2.24, 2.32, 2.24, 2.21, 2.21, 2.21, 2.21, 2.25, 2.21, 2.24, 2.29,
    2.35, 2.23, 2.32, 2.21, 2.22, 2.23, 2.23
])

Li_2022_uncert = np.array([
    0.045, 0.021, 0.048, 0.043, 0.066, 0.040, 0.035, 0.048, 0.042, 0.022, 0.074,
    0.044, 0.053, 0.037, 0.085, 0.022, 0.058, 0.021, 0.052, 0.044, 0.047
])

Li_2022_data     = np.array(list(zip(Li_2022_zs, Li_2022_grads)))
Li_2022_up_err   = np.array(list(zip(Li_2022_zs, Li_2022_grads + Li_2022_uncert)))
Li_2022_down_err = np.array(list(zip(Li_2022_zs, Li_2022_grads - Li_2022_uncert)))


Ju_2024_grads = np.array([
    -0.0244, 0.0015, 0.0211, -0.0013, -0.0214, 0.0081, -0.0162, 0.0059, -0.0241,
    -0.0313, 0.0046, 0.0085, -0.0167, -0.0336, -0.0274, -0.0238, -0.0113, 0.0068,
    -0.0157, -0.0302, -0.0114, -0.0001, -0.0020, -0.0125, -0.0035
])

Ju_2024_zs = np.array([
    1.04, 1.17, 0.98, 1.08, 1.59, 1.17, 1.28, 1.68, 1.10, 1.57, 1.18, 0.98, 0.74, 0.74, 1.51, 1.01,
    0.76, 1.05, 1.04, 1.24, 0.89, 0.95, 1.54, 0.82, 0.76
])

Ju_2024_uncert = np.array([
    0.0066, 0.022, 0.0247, 0.0117, 0.0072, 0.0062, 0.0170, 0.0384, 0.0053, 0.0142, 0.0160, 0.0056,
    0.0221, 0.0051, 0.0116, 0.0083, 0.0066, 0.0071, 0.0090, 0.0126, 0.0215, 0.0144, 0.0145, 0.0095, 
    0.0225
])

Ju_2024_data     = np.array(list(zip(Ju_2024_zs, Ju_2024_grads)))
Ju_2024_up_err   = np.array(list(zip(Ju_2024_zs, Ju_2024_grads + Ju_2024_uncert)))
Ju_2024_down_err = np.array(list(zip(Ju_2024_zs, Ju_2024_grads - Ju_2024_uncert)))

############## ALL ##############

Venturi_2024  = [Venturi_2024_data , Venturi_2024_upp_err , Venturi_2024_down_err]
Vallini_2024  = [Vallini_2024_data , Vallini_2024_upp_err , Vallini_2024_down_err]
Troncoso_2014 = [Troncoso_2014_data, Troncoso_2014_upp_err, Troncoso_2014_down_err]
Arribas_2023  = [Arribas_2023_data ]
Wang_2022     = [Wang_2022_data    , Wang_2022_up_err     , Wang_2022_down_err]
Curti_2020    = [Curti_2020_data   , Curti_2020_up_err    , Curti_2020_down_err]
Wang_2017     = [Wang_2017_data    , Wang_2017_up_err     , Wang_2017_down_err]
Leethochawalit_2016 = [Leethochawalit_2016_data, Leethochawalit_2016_up_err, Leethochawalit_2016_down_err ]
Swinbank_2012 = [Swinbank_2012_data, Swinbank_2012_up_err , Swinbank_2012_down_err]
Rupke_2010    = [Rupke_2010_data]
Carton_2018   = [Carton_2018_data, Carton_2018_up_err , Carton_2018_down_err]
Grasha_2022   = [Grasha_2022_data, Grasha_2022_up_err , Grasha_2022_down_err]
Queryrl_2012  = [Queryrl_2012_data, Queryrl_2012_up_err, Queryrl_2012_down_err]
Forester_2021 = [Forester_2021_data, Forester_2021_up_err, Forester_2021_down_err]
Li_2022       = [Li_2022_data, Li_2022_up_err, Li_2022_down_err]
Ju_2024       = [Ju_2024_data, Ju_2024_up_err, Ju_2024_down_err]

def scatter(ax, data_list, color, marker, ms=4, alpha=0.33):
    data = data_list[0]
    up_err = data_list[1]
    down_err = data_list[2]

    tmp_upp = up_err[:,1] - data[:,1]
    tmp_down = data[:,1] - down_err[:,1] 
        
    ax.errorbar(data[:,0],data[:,1], yerr=(tmp_upp, tmp_down), ls='None',
                capsize=3, color=color, marker=marker, mfc='white', ms=ms,
                alpha=alpha, zorder=-1, rasterized=True)
    
def scatter_no_errbars(ax, data_list, color, marker, ms=4):
    data = data_list[0]
    
    ax.scatter(data[:,0], data[:,1], marker=marker, color=color, 
               facecolors='white', s=ms**2,alpha=0.33, zorder=-1, rasterized=True)
    
def plot_all(ax,err_bar=True):
    
    function = scatter
    if err_bar == False:
        function = scatter_no_errbars
    
    function(ax, Venturi_2024 , color='gray', marker='s',alpha=0.75)
    function(ax, Vallini_2024 , color='gray', marker='s',alpha=0.75)
    function(ax, Troncoso_2014, color='gray', marker='s',alpha=0.5)
    function(ax, Wang_2022    , color='gray', marker='s')
    function(ax, Curti_2020   , color='gray', marker='s')
    function(ax, Wang_2017    , color='gray', marker='s')
    function(ax, Leethochawalit_2016, color='gray', marker='s')
    function(ax, Swinbank_2012, color='gray', marker='s')
    function(ax, Carton_2018  , color='gray', marker='s', alpha=0.25)
    function(ax, Grasha_2022  , color='gray', marker='s')
    function(ax, Queryrl_2012 , color='gray', marker='s')
    function(ax, Forester_2021, color='gray', marker='s')
    function(ax, Li_2022      , color='gray', marker='s')
    function(ax, Ju_2024      , color='gray', marker='s')
    
    scatter_no_errbars(ax, Arribas_2023, color='gray', marker='s')
    scatter_no_errbars(ax, Rupke_2010, color='gray', marker='s')

if __name__ == "__main__":
    print(np.median(gs[mask]))
#     ax = plt.gca()
    
#     scatter(ax, Venturi_2024, color='k', marker='s')
#     scatter(ax, Vallini_2024, color='g', marker='s')
#     scatter(ax, Troncoso_2014, color='b', marker='s')
    
#     xmin, xmax = ax.get_xlim()
#     ax.set_xlim(xmax, xmin)
#     plt.savefig('test')
#     print("Hello World!")