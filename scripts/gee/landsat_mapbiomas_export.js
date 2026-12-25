/**
 * Phase B extraction: harmonized Landsat NDVI (five-year windows) and MapBiomas maps for the
 * São Paulo Metropolitan Region (SPMR). Google Earth Engine Code Editor script.
 *
 * How to use: paste the script in https://code.earthengine.google.com, set STEP below, press
 * Run, then start the exports in the "Tasks" tab. Files go to Google Drive, folder DRIVE_FOLDER.
 *
 *   STEP 0  inventory   scenes per sensor and window, native pixel grid, MapBiomas versions
 *   STEP 1  pairs       Landsat-7 x Landsat-8 pixel pairs (2013-2016, 8 days apart, same path/row)
 *                       -> run fit_harmonization.py and copy its red/nir values to LOCAL below
 *   STEP 2  ndvi        annual and window NDVI (HARMONIZATION = 'local' is the main result;
 *                       'roy' and 'none' export the window mean only, for comparison)
 *   STEP 3  mapbiomas   annual land-cover classes, 1998-2024, on the native MapBiomas grid
 *   STEP 5  pairsTM     test: Landsat-5 x Landsat-7 pairs 8 days apart (1999-2002 and 2008-2011), to
 *                       check the assumption that TM and ETM+ are equivalent
 *   STEP 4  pairs1day   design discarded on 23 Dec 2026: pairs up to 1 day apart, which exist only
 *                       in the overlap of paths 218 and 219 (east, 10% of the area, no urban land)
 *
 * No boundary or census layer is uploaded: statistics per IBGE grid cell are computed
 * afterwards by build_cell_table.py, with the exact fraction of each pixel inside the cell.
 */

// ---------------------------------------------------------------- settings
// STEP selects which function runs at the end of the script (see the list in the header).
var STEP = 0;
var HARMONIZATION = 'local';            // STEP 2: 'local', 'roy' or 'none'
var DRIVE_FOLDER = 'GEE_RMSP_FaseB';

// OLI = intercept + slope * (TM or ETM+), surface reflectance, ordinary least squares.
// [intercept, slope] per band. Landsat-5/7 reflectance is multiplied by the slope and the intercept is
// added, which puts it on the Landsat-8/9 scale before the NDVI is computed.
var LOCAL = {red: [-0.00139, 0.94126], nir: [-0.00172, 1.03858]};   // from fit_harmonization.py
var ROY = {red: [0.0061, 0.9047], nir: [0.0412, 0.8462]};   // Roy et al. (2016), Table 2

// Quality rules: an annual composite needs at least MIN_OBS clear observations of the pixel, and a
// window mean needs at least MIN_YEARS valid annual composites; otherwise the pixel is left empty.
var MIN_OBS = 3;                        // valid observations per year
var MIN_YEARS = 3;                      // valid years per window
var DRY_SEASON = [4, 9];                // April-September (sensitivity test)
var WINDOWS = {
  W2000: {years: [1998, 2002], single: 2000, sensors: ['L5', 'L7']},
  W2010: {years: [2008, 2012], single: 2010, sensors: ['L5', 'L7']},
  W2022: {years: [2020, 2024], single: 2022, sensors: ['L8', 'L9']}   // L7 out: orbit drift
};

var MAPBIOMAS = 'projects/mapbiomas-public/assets/brazil/lulc/v1';    // Earth Engine catalogue
var MAPBIOMAS_COLLECTION = 11;
var LULC_YEARS = [1998, 2024];

// SPMR (39 municipalities, IBGE 2022) + buffer of at least 1 km, simplified, lon/lat.
// The buffer keeps the border cells of the IBGE grid complete; the clip to the SPMR itself is done
// later, per cell, in build_cell_table.py.
var AOI = ee.Geometry.Polygon([
  [-47.2138,-23.9784],[-47.2200,-23.9672],[-47.2201,-23.9631],[-47.2184,-23.9589],
  [-47.2123,-23.9519],[-47.2135,-23.9441],[-47.2105,-23.9335],[-47.2039,-23.9285],
  [-47.2005,-23.9209],[-47.1950,-23.9178],[-47.1879,-23.9176],[-47.1690,-23.9227],
  [-47.1653,-23.9144],[-47.1595,-23.9106],[-47.1552,-23.9055],[-47.1556,-23.8984],
  [-47.1514,-23.8927],[-47.1507,-23.8861],[-47.1447,-23.8754],[-47.1407,-23.8571],
  [-47.1297,-23.8435],[-47.1281,-23.8370],[-47.1244,-23.8325],[-47.1193,-23.8299],
  [-47.1138,-23.8294],[-47.1043,-23.8331],[-47.1009,-23.8360],[-47.0914,-23.8357],
  [-47.0783,-23.8324],[-47.0675,-23.8272],[-47.0624,-23.8276],[-47.0542,-23.8310],
  [-47.0474,-23.8263],[-47.0403,-23.8246],[-47.0343,-23.8251],[-47.0294,-23.8278],
  [-47.0277,-23.8268],[-47.0293,-23.8207],[-47.0275,-23.8120],[-47.0224,-23.8059],
  [-47.0152,-23.8034],[-47.0209,-23.8011],[-47.0283,-23.7956],[-47.0354,-23.7799],
  [-47.0400,-23.7774],[-47.0436,-23.7730],[-47.0453,-23.7681],[-47.0447,-23.7636],
  [-47.0479,-23.7550],[-47.0478,-23.7471],[-47.0573,-23.7407],[-47.0634,-23.7274],
  [-47.0737,-23.7120],[-47.0742,-23.7072],[-47.0724,-23.7000],[-47.0745,-23.6919],
  [-47.0811,-23.6906],[-47.0849,-23.6879],[-47.0892,-23.6795],[-47.0954,-23.6718],
  [-47.0965,-23.6675],[-47.0922,-23.6479],[-47.0844,-23.6427],[-47.0796,-23.6366],
  [-47.0706,-23.6347],[-47.0713,-23.6270],[-47.0667,-23.6138],[-47.0616,-23.6086],
  [-47.0520,-23.6039],[-47.0476,-23.5937],[-47.0441,-23.5895],[-47.0435,-23.5808],
  [-47.0404,-23.5755],[-47.0419,-23.5685],[-47.0397,-23.5621],[-47.0348,-23.5581],
  [-47.0266,-23.5561],[-47.0237,-23.5525],[-47.0253,-23.5410],[-47.0236,-23.5314],
  [-47.0188,-23.5268],[-47.0087,-23.5231],[-47.0082,-23.5142],[-47.0292,-23.4863],
  [-47.0287,-23.4703],[-47.0241,-23.4633],[-47.0253,-23.4540],[-47.0352,-23.4519],
  [-47.0463,-23.4428],[-47.0492,-23.4372],[-47.0487,-23.4318],[-47.0528,-23.4243],
  [-47.0532,-23.4162],[-47.0504,-23.3997],[-47.0543,-23.3863],[-47.0524,-23.3804],
  [-47.0481,-23.3755],[-47.0544,-23.3546],[-47.0534,-23.3473],[-47.0496,-23.3434],
  [-47.0370,-23.3365],[-47.0247,-23.3338],[-46.9999,-23.3209],[-46.9943,-23.3203],
  [-46.9865,-23.3219],[-46.9672,-23.3131],[-46.9623,-23.3128],[-46.9573,-23.3145],
  [-46.9507,-23.3134],[-46.9435,-23.3096],[-46.9378,-23.3029],[-46.9269,-23.2979],
  [-46.9092,-23.2974],[-46.8985,-23.2912],[-46.8933,-23.2824],[-46.8865,-23.2792],
  [-46.8834,-23.2755],[-46.8711,-23.2676],[-46.8588,-23.2682],[-46.8523,-23.2729],
  [-46.8471,-23.2712],[-46.8414,-23.2715],[-46.8330,-23.2682],[-46.8224,-23.2693],
  [-46.8150,-23.2650],[-46.8131,-23.2523],[-46.8094,-23.2483],[-46.8049,-23.2464],
  [-46.7989,-23.2466],[-46.7892,-23.2507],[-46.7812,-23.2460],[-46.7749,-23.2459],
  [-46.7694,-23.2484],[-46.7619,-23.2435],[-46.7549,-23.2427],[-46.7480,-23.2398],
  [-46.7424,-23.2395],[-46.7351,-23.2415],[-46.7300,-23.2384],[-46.7248,-23.2376],
  [-46.7189,-23.2388],[-46.7133,-23.2425],[-46.7058,-23.2408],[-46.6991,-23.2414],
  [-46.6875,-23.2466],[-46.6791,-23.2473],[-46.6711,-23.2452],[-46.6562,-23.2488],
  [-46.6476,-23.2445],[-46.6428,-23.2438],[-46.6345,-23.2466],[-46.6331,-23.2389],
  [-46.6291,-23.2338],[-46.6249,-23.2211],[-46.6194,-23.2172],[-46.6081,-23.2151],
  [-46.5996,-23.2183],[-46.5938,-23.2252],[-46.5851,-23.2221],[-46.5748,-23.2217],
  [-46.5505,-23.2258],[-46.5438,-23.2295],[-46.5318,-23.2296],[-46.5208,-23.2266],
  [-46.5113,-23.2274],[-46.5058,-23.2312],[-46.5037,-23.2371],[-46.4973,-23.2385],
  [-46.4925,-23.2430],[-46.4842,-23.2470],[-46.4687,-23.2633],[-46.4620,-23.2598],
  [-46.4540,-23.2605],[-46.4478,-23.2592],[-46.4329,-23.2646],[-46.4242,-23.2741],
  [-46.4226,-23.2806],[-46.4173,-23.2861],[-46.4156,-23.2912],[-46.4121,-23.2889],
  [-46.4090,-23.2818],[-46.4032,-23.2770],[-46.3939,-23.2751],[-46.3866,-23.2683],
  [-46.3794,-23.2674],[-46.3708,-23.2642],[-46.3671,-23.2586],[-46.3606,-23.2532],
  [-46.3558,-23.2445],[-46.3515,-23.2420],[-46.3427,-23.2405],[-46.3262,-23.2263],
  [-46.3215,-23.2202],[-46.3190,-23.2140],[-46.3217,-23.2053],[-46.3203,-23.1967],
  [-46.3142,-23.1890],[-46.2955,-23.1834],[-46.2919,-23.1766],[-46.2847,-23.1729],
  [-46.2773,-23.1731],[-46.2678,-23.1769],[-46.2582,-23.1749],[-46.2510,-23.1765],
  [-46.2446,-23.1750],[-46.2311,-23.1766],[-46.2211,-23.1804],[-46.2161,-23.1868],
  [-46.1998,-23.1972],[-46.1908,-23.2001],[-46.1853,-23.2058],[-46.1829,-23.2134],
  [-46.1713,-23.2190],[-46.1647,-23.2206],[-46.1592,-23.2242],[-46.1504,-23.2250],
  [-46.1446,-23.2283],[-46.1412,-23.2363],[-46.1445,-23.2461],[-46.1377,-23.2489],
  [-46.1341,-23.2555],[-46.1345,-23.2598],[-46.1377,-23.2653],[-46.1282,-23.2764],
  [-46.1136,-23.2744],[-46.1050,-23.2786],[-46.1017,-23.2842],[-46.1015,-23.2921],
  [-46.0939,-23.2958],[-46.0878,-23.3051],[-46.0862,-23.3213],[-46.0757,-23.3302],
  [-46.0653,-23.3346],[-46.0582,-23.3427],[-46.0561,-23.3478],[-46.0517,-23.3507],
  [-46.0417,-23.3626],[-46.0383,-23.3699],[-46.0327,-23.3765],[-46.0280,-23.3782],
  [-46.0194,-23.3771],[-46.0146,-23.3741],[-46.0062,-23.3728],[-45.9977,-23.3755],
  [-45.9926,-23.3790],[-45.9874,-23.3875],[-45.9858,-23.3981],[-45.9819,-23.4077],
  [-45.9741,-23.4089],[-45.9681,-23.4158],[-45.9625,-23.4172],[-45.9581,-23.4203],
  [-45.9493,-23.4369],[-45.9414,-23.4456],[-45.9401,-23.4514],[-45.9415,-23.4596],
  [-45.9461,-23.4729],[-45.9504,-23.4776],[-45.9460,-23.4848],[-45.9357,-23.4841],
  [-45.9164,-23.4908],[-45.9109,-23.4947],[-45.9061,-23.4900],[-45.8974,-23.4864],
  [-45.8934,-23.4830],[-45.8781,-23.4789],[-45.8703,-23.4733],[-45.8581,-23.4706],
  [-45.8517,-23.4643],[-45.8406,-23.4613],[-45.8329,-23.4636],[-45.8265,-23.4697],
  [-45.8247,-23.4754],[-45.8137,-23.4796],[-45.8080,-23.4841],[-45.7956,-23.4803],
  [-45.7834,-23.4832],[-45.7777,-23.4885],[-45.7759,-23.4969],[-45.7696,-23.4965],
  [-45.7598,-23.5004],[-45.7524,-23.5008],[-45.7459,-23.5057],[-45.7441,-23.5118],
  [-45.7463,-23.5181],[-45.7434,-23.5220],[-45.7421,-23.5280],[-45.7351,-23.5360],
  [-45.7347,-23.5505],[-45.7304,-23.5570],[-45.7295,-23.5619],[-45.7238,-23.5652],
  [-45.7197,-23.5714],[-45.7192,-23.5766],[-45.7226,-23.5839],[-45.7220,-23.5875],
  [-45.7126,-23.5926],[-45.7067,-23.5908],[-45.7019,-23.5914],[-45.6957,-23.5955],
  [-45.6920,-23.6003],[-45.6901,-23.6107],[-45.6853,-23.6201],[-45.6831,-23.6297],
  [-45.6840,-23.6352],[-45.6874,-23.6396],[-45.6924,-23.6425],[-45.6995,-23.6527],
  [-45.7052,-23.6557],[-45.7108,-23.6562],[-45.7209,-23.6645],[-45.7265,-23.6668],
  [-45.7353,-23.6773],[-45.7475,-23.6814],[-45.7568,-23.6821],[-45.7635,-23.6880],
  [-45.7750,-23.6936],[-45.7855,-23.6925],[-45.7972,-23.6938],[-45.8030,-23.6917],
  [-45.8067,-23.6875],[-45.8252,-23.6869],[-45.8356,-23.6844],[-45.8460,-23.6775],
  [-45.8490,-23.6733],[-45.8496,-23.6673],[-45.8453,-23.6589],[-45.8500,-23.6636],
  [-45.8559,-23.6660],[-45.8784,-23.6648],[-45.8851,-23.6680],[-45.8935,-23.6675],
  [-45.8984,-23.6729],[-45.9055,-23.6754],[-45.9086,-23.6838],[-45.9083,-23.6909],
  [-45.9106,-23.6952],[-45.9238,-23.7065],[-45.9332,-23.7117],[-45.9519,-23.7130],
  [-45.9608,-23.7107],[-45.9654,-23.7078],[-45.9758,-23.7063],[-45.9792,-23.7077],
  [-45.9870,-23.7153],[-45.9958,-23.7163],[-46.0033,-23.7190],[-46.0108,-23.7243],
  [-46.0197,-23.7266],[-46.0273,-23.7304],[-46.0384,-23.7318],[-46.0537,-23.7284],
  [-46.0587,-23.7361],[-46.0637,-23.7392],[-46.0749,-23.7432],[-46.0905,-23.7442],
  [-46.1011,-23.7471],[-46.1071,-23.7464],[-46.1112,-23.7440],[-46.1177,-23.7367],
  [-46.1188,-23.7290],[-46.1210,-23.7295],[-46.1274,-23.7350],[-46.1395,-23.7372],
  [-46.1430,-23.7411],[-46.1512,-23.7462],[-46.1564,-23.7470],[-46.1665,-23.7452],
  [-46.1678,-23.7504],[-46.1707,-23.7539],[-46.1757,-23.7563],[-46.1805,-23.7567],
  [-46.1859,-23.7625],[-46.1925,-23.7650],[-46.2124,-23.7614],[-46.2194,-23.7548],
  [-46.2333,-23.7484],[-46.2351,-23.7501],[-46.2355,-23.7559],[-46.2393,-23.7632],
  [-46.2525,-23.7762],[-46.2591,-23.7787],[-46.2694,-23.7777],[-46.2835,-23.7894],
  [-46.2887,-23.7957],[-46.2979,-23.7990],[-46.3111,-23.8116],[-46.3204,-23.8139],
  [-46.3278,-23.8114],[-46.3319,-23.8052],[-46.3320,-23.7938],[-46.3348,-23.7927],
  [-46.3393,-23.7968],[-46.3501,-23.8015],[-46.3641,-23.8030],[-46.3685,-23.8110],
  [-46.3781,-23.8193],[-46.3846,-23.8206],[-46.3925,-23.8251],[-46.4011,-23.8233],
  [-46.4130,-23.8287],[-46.4211,-23.8349],[-46.4278,-23.8366],[-46.4264,-23.8449],
  [-46.4333,-23.8559],[-46.4377,-23.8596],[-46.4456,-23.8621],[-46.4496,-23.8731],
  [-46.4582,-23.8771],[-46.4747,-23.8937],[-46.4812,-23.8966],[-46.4831,-23.9018],
  [-46.4893,-23.9093],[-46.4992,-23.9148],[-46.5099,-23.9156],[-46.5127,-23.9197],
  [-46.5236,-23.9264],[-46.5277,-23.9315],[-46.5340,-23.9344],[-46.5401,-23.9411],
  [-46.5430,-23.9473],[-46.5596,-23.9631],[-46.5692,-23.9648],[-46.5918,-23.9757],
  [-46.6004,-23.9753],[-46.6079,-23.9799],[-46.6209,-23.9825],[-46.6174,-23.9899],
  [-46.6203,-23.9979],[-46.6349,-24.0074],[-46.6465,-24.0120],[-46.6522,-24.0122],
  [-46.6570,-24.0104],[-46.6679,-23.9994],[-46.6782,-23.9999],[-46.6874,-23.9957],
  [-46.6936,-23.9998],[-46.7037,-24.0024],[-46.7128,-24.0068],[-46.7239,-24.0051],
  [-46.7322,-24.0063],[-46.7403,-24.0038],[-46.7481,-24.0070],[-46.7584,-24.0162],
  [-46.7686,-24.0192],[-46.7761,-24.0180],[-46.7844,-24.0103],[-46.7865,-24.0017],
  [-46.7842,-23.9964],[-46.7794,-23.9925],[-46.7706,-23.9763],[-46.7740,-23.9719],
  [-46.7801,-23.9686],[-46.7868,-23.9582],[-46.7925,-23.9539],[-46.7985,-23.9529],
  [-46.8031,-23.9500],[-46.8086,-23.9509],[-46.8115,-23.9530],[-46.8131,-23.9610],
  [-46.8193,-23.9670],[-46.8246,-23.9690],[-46.8302,-23.9685],[-46.8339,-23.9715],
  [-46.8397,-23.9733],[-46.8478,-23.9818],[-46.8557,-23.9845],[-46.8635,-23.9903],
  [-46.8599,-23.9937],[-46.8575,-23.9991],[-46.8575,-24.0136],[-46.8559,-24.0197],
  [-46.8576,-24.0254],[-46.8658,-24.0331],[-46.8759,-24.0350],[-46.8802,-24.0455],
  [-46.8934,-24.0549],[-46.8999,-24.0570],[-46.9211,-24.0538],[-46.9289,-24.0558],
  [-46.9388,-24.0521],[-46.9518,-24.0559],[-46.9529,-24.0610],[-46.9567,-24.0664],
  [-46.9658,-24.0715],[-46.9751,-24.0746],[-46.9818,-24.0747],[-46.9901,-24.0696],
  [-46.9957,-24.0686],[-47.0012,-24.0737],[-47.0081,-24.0748],[-47.0262,-24.0674],
  [-47.0352,-24.0599],[-47.0384,-24.0550],[-47.0391,-24.0490],[-47.0431,-24.0394],
  [-47.0469,-24.0366],[-47.0522,-24.0350],[-47.0565,-24.0308],[-47.0625,-24.0349],
  [-47.0692,-24.0362],[-47.0966,-24.0275],[-47.1016,-24.0237],[-47.1041,-24.0162],
  [-47.1106,-24.0088],[-47.1125,-24.0139],[-47.1163,-24.0173],[-47.1255,-24.0196],
  [-47.1336,-24.0242],[-47.1395,-24.0250],[-47.1553,-24.0205],[-47.1677,-24.0140],
  [-47.1992,-24.0122],[-47.2060,-24.0099],[-47.2106,-24.0053],[-47.2124,-23.9980],
  [-47.2108,-23.9931],[-47.2052,-23.9868],[-47.2063,-23.9831],[-47.2138,-23.9784]
], null, false);

// Output grid: SIRGAS 2000 / UTM 23S, 30 m, aligned to the native Landsat grid (UTM 23N,
// pixel edges at 15 + 30k m; 23S northing = 23N northing + 10,000,000), so that scenes in
// zone 23 are not resampled.
var CRS = 'EPSG:31983';
var TRANSFORM = [30, 0, 15, 0, -30, 25];

// ---------------------------------------------------------------- Landsat
// Collection 2, Level 2 (surface reflectance) of each sensor. TM and ETM+ ("old": true) have red and
// NIR in bands 3 and 4; OLI (Landsat-8/9) in bands 4 and 5. Only "old" sensors are harmonized.
var SENSORS = {
  L5: {id: 'LANDSAT/LT05/C02/T1_L2', red: 'SR_B3', nir: 'SR_B4', old: true},
  L7: {id: 'LANDSAT/LE07/C02/T1_L2', red: 'SR_B3', nir: 'SR_B4', old: true},
  L8: {id: 'LANDSAT/LC08/C02/T1_L2', red: 'SR_B4', nir: 'SR_B5', old: false},
  L9: {id: 'LANDSAT/LC09/C02/T1_L2', red: 'SR_B4', nir: 'SR_B5', old: false}
};

function scenes(sensor, start, end) {   // end is exclusive
  return ee.ImageCollection(SENSORS[sensor].id).filterBounds(AOI).filterDate(start, end);
}

// Scaled red and NIR reflectance. Drops fill, dilated cloud, cirrus, cloud, shadow and snow
// (QA_PIXEL bits 0-5), any saturated band (QA_RADSAT) and reflectance outside [0, 1].
// 0.0000275 and -0.2 are the USGS scale factor and offset of Collection 2 surface reflectance.
// bitwiseAnd(63) keeps the first six QA bits; the pixel is used only if all of them are 0.
function reflectance(sensor) {
  var s = SENSORS[sensor];
  return function (img) {
    var sr = img.select([s.red, s.nir], ['red', 'nir']).multiply(0.0000275).add(-0.2);
    var ok = img.select('QA_PIXEL').bitwiseAnd(63).eq(0)
      .and(img.select('QA_RADSAT').eq(0))
      .and(sr.gte(0).and(sr.lte(1)).reduce(ee.Reducer.min()));
    return sr.updateMask(ok).copyProperties(img, ['system:time_start']);
  };
}

// NDVI of one scene; for TM/ETM+ the harmonization is applied to red and NIR first (coef = null
// means no correction).
function ndviOf(sensor, coef) {
  var clean = reflectance(sensor);
  return function (img) {
    var sr = ee.Image(clean(img));
    if (SENSORS[sensor].old && coef) {
      sr = sr.multiply(ee.Image.constant([coef.red[1], coef.nir[1]]))
        .add(ee.Image.constant([coef.red[0], coef.nir[0]]));
    }
    return sr.normalizedDifference(['nir', 'red']).rename('ndvi').toFloat()
      .set('system:time_start', img.get('system:time_start'));
  };
}

// All NDVI scenes of the given sensors between two dates, in one collection.
function ndviCollection(sensors, start, end, coef) {
  var out = ee.ImageCollection([]);
  sensors.forEach(function (s) {
    out = out.merge(scenes(s, start, end).map(ndviOf(s, coef)));
  });
  return out;
}

// List of the years of a window, e.g. [2008, 2009, 2010, 2011, 2012].
function years(w) {
  var list = [];
  for (var y = w.years[0]; y <= w.years[1]; y++) list.push(y);
  return list;
}

// Median and number of valid observations; the median is masked below MIN_OBS.
// The annual value is the median of the clear observations of the year, which is robust to residual
// clouds and shadows that the QA bits missed.
function composite(col, name) {
  // An empty image guarantees the band when a sensor has no scenes.
  var safe = col.merge(ee.ImageCollection([ee.Image(0).rename('ndvi').toFloat().selfMask()]));
  var n = safe.count().unmask(0).rename('n_' + name);
  return safe.median().updateMask(n.gte(MIN_OBS)).rename('ndvi_' + name).addBands(n);
}

// Mean of the annual medians, and number of valid years.
// The window value is the mean of the annual medians, so every year weighs the same even if one year
// has many more clear scenes than another.
function windowMean(annual, name) {
  var stack = ee.ImageCollection(annual.map(function (img) { return img.rename('v'); }));
  var n = stack.count().unmask(0).rename('years_' + name);
  return stack.mean().updateMask(n.gte(MIN_YEARS)).rename('ndvi_' + name).addBands(n);
}

// ---------------------------------------------------------------- MapBiomas
function mapbiomas() {
  return ee.ImageCollection(MAPBIOMAS).filter(ee.Filter.eq('collection_id', MAPBIOMAS_COLLECTION));
}

// MapBiomas publishes one image per year; mosaic() joins the tiles of that year into one band.
function lulc(first, last) {            // one band per year, class_YYYY
  var bands = [];
  for (var y = first; y <= last; y++) {
    bands.push(mapbiomas().filter(ee.Filter.eq('year', y)).select('classification')
      .mosaic().rename('class_' + y));
  }
  return ee.Image.cat(bands);
}

function sameClass(first, last) {       // 1 where the class never changed
  var img = lulc(first, last);
  return img.reduce(ee.Reducer.min()).eq(img.reduce(ee.Reducer.max()));
}

// ---------------------------------------------------------------- exports
// Every image is exported on the same 30 m grid (CRS + TRANSFORM), with masked pixels written as nodata.
function exportImage(img, name, nodata) {
  Export.image.toDrive({
    image: img.clip(AOI).unmask(nodata, false), description: name, fileNamePrefix: name, folder: DRIVE_FOLDER,
    region: AOI, crs: CRS, crsTransform: TRANSFORM, maxPixels: 1e10,
    formatOptions: {noData: nodata}
  });
}

function exportTable(fc, name, columns) {
  Export.table.toDrive({
    collection: fc, description: name, fileNamePrefix: name, folder: DRIVE_FOLDER,
    fileFormat: 'CSV', selectors: columns
  });
}

// ---------------------------------------------------------------- STEP 0
// STEP 0: lists the scenes of every sensor and window (plus the 2013-2016 calibration period) and
// prints the native pixel grid and the MapBiomas collections available, to check the settings.
function inventory() {
  var periods = Object.keys(WINDOWS).map(function (k) {
    return {name: k, years: WINDOWS[k].years, sensors: WINDOWS[k].sensors};
  });
  periods.push({name: 'calibration', years: [2013, 2016], sensors: ['L7', 'L8']});
  var rows = ee.FeatureCollection([]);
  periods.forEach(function (p) {
    p.sensors.forEach(function (s) {
      var col = scenes(s, p.years[0] + '-01-01', (p.years[1] + 1) + '-01-01');
      print(p.name + ' ' + s + ': scenes', col.size());
      rows = rows.merge(ee.FeatureCollection(col.map(function (img) {
        return ee.Feature(null, {
          period: p.name, sensor: s, scene: img.get('system:index'),
          date: img.date().format('YYYY-MM-dd'), path: img.get('WRS_PATH'), row: img.get('WRS_ROW'),
          cloud_cover: img.get('CLOUD_COVER'), utm_zone: img.get('UTM_ZONE'),
          processing_software: img.get('PROCESSING_SOFTWARE_VERSION')
        });
      })));
    });
  });
  exportTable(rows, 'scenes', ['period', 'sensor', 'scene', 'date', 'path', 'row', 'cloud_cover',
    'utm_zone', 'processing_software']);
  print('Native Landsat grid (origin mod 30: x = 15; y = 15 in zone 23N or 25 in zone 23S)',
    scenes('L8', '2022-01-01', '2023-01-01').first().select('SR_B4').projection());
  print('MapBiomas collections in the catalogue',
    ee.ImageCollection(MAPBIOMAS).aggregate_histogram('collection_id'));
  print('MapBiomas: first image (check property names)', ee.ImageCollection(MAPBIOMAS).first());
  print('MapBiomas collection ' + MAPBIOMAS_COLLECTION + ': years',
    mapbiomas().aggregate_array('year').distinct().sort());
  Map.centerObject(AOI, 9);
  Map.addLayer(AOI, {}, 'SPMR + 1 km');
}

// ---------------------------------------------------------------- STEP 1
// Same path/row, 8 days before and after: same view geometry, and the whole SPMR is covered.
// Random points where the MapBiomas class did not change in 2013-2016.
function pairs() {
  var grid = ee.Projection(CRS, TRANSFORM);
  // 4,500 random points (seed 2026) where the class did not change in 2013-2016; "invariant" marks the
  // points whose class never changed in 1998-2024 (used for the pseudo-invariant check).
  var points = lulc(2015, 2015).rename('class').updateMask(sameClass(2013, 2016))
    .addBands(sameClass(LULC_YEARS[0], LULC_YEARS[1]).unmask(0).rename('invariant'))
    .sampleRegions({
      collection: ee.FeatureCollection.randomPoints(AOI, 4500, 2026),
      scale: 30, projection: grid, geometries: true
    });
  var l7 = scenes('L7', '2013-01-01', '2017-01-10');
  var l8 = scenes('L8', '2013-01-01', '2017-01-01').filter(ee.Filter.inList('WRS_PATH', [218, 219]));
  var empty = ee.Image.constant([0, 0]).toFloat().rename(['red', 'nir']).selfMask();
  // For every Landsat-8 scene, look for the Landsat-7 scene of the same path/row 8 days before or after
  // (+/- 1 day of tolerance) and sample both at the points. An empty image is merged so that the bands
  // exist even when no Landsat-7 scene is found (those points come out empty and are dropped later).
  var samples = ee.FeatureCollection([-8, 8].map(function (offset) {
    return ee.FeatureCollection(l8.map(function (img8) {
      var day7 = img8.date().advance(offset, 'day');
      var same = l7.filter(ee.Filter.eq('WRS_PATH', img8.get('WRS_PATH')))
        .filter(ee.Filter.eq('WRS_ROW', img8.get('WRS_ROW')))
        .filterDate(day7.advance(-1, 'day'), day7.advance(1, 'day'))
        .map(reflectance('L7')).map(function (i) { return ee.Image(i).toFloat(); });
      var img = same.merge(ee.ImageCollection([empty])).mosaic().rename(['red7', 'nir7'])
        .addBands(ee.Image(reflectance('L8')(img8)).toFloat().rename(['red8', 'nir8']))
        .multiply(10000).round().toInt16();          // reflectance x 10,000
      return img.sampleRegions({
        collection: points.filterBounds(img8.geometry()), scale: 30, projection: grid,
        properties: ['class', 'invariant'], geometries: false
      }).map(function (f) {
        return f.set({off: offset, date_l8: img8.date().format('YYYYMMdd'),
          path: img8.get('WRS_PATH'), row: img8.get('WRS_ROW')});
      });
    })).flatten();
  })).flatten();
  exportTable(samples, 'pairs_l7_l8_8days_2013_2016',
    ['off', 'date_l8', 'path', 'row', 'red7', 'nir7', 'red8', 'nir8', 'class', 'invariant']);
}

// ---------------------------------------------------------------- STEP 2
// STEP 2: for each window, annual composites, window mean, dry-season window mean (April-September),
// median of all scenes of the window and the single-year composites; exported as one multiband GeoTIFF.
function ndvi() {
  var coef = {local: LOCAL, roy: ROY, none: null}[HARMONIZATION];
  if (coef === undefined) throw new Error('HARMONIZATION must be local, roy or none');
  if (coef && !(coef.red && coef.nir)) {
    throw new Error('Fill LOCAL with the coefficients of fit_harmonization.py (after STEP 1)');
  }
  Object.keys(WINDOWS).forEach(function (key) {
    var w = WINDOWS[key];
    // Landsat-8/9 are the reference scale: 'roy' and 'none' would repeat the main result.
    if (HARMONIZATION !== 'local' && !SENSORS[w.sensors[0]].old) return;
    var all = ndviCollection(w.sensors, w.years[0] + '-01-01', (w.years[1] + 1) + '-01-01', coef);
    var annual = years(w).map(function (y) {
      return composite(all.filterDate(y + '-01-01', (y + 1) + '-01-01'), String(y));
    });
    var mean = windowMean(annual.map(function (c) { return c.select(0); }), 'window');
    var out = mean;
    if (HARMONIZATION === 'local') {
      var dry = years(w).map(function (y) {
        return composite(all.filterDate(y + '-01-01', (y + 1) + '-01-01')
          .filter(ee.Filter.calendarRange(DRY_SEASON[0], DRY_SEASON[1], 'month')), 'dry').select(0);
      });
      out = out.addBands(windowMean(dry, 'dry'))
        .addBands(all.median().rename('ndvi_median_all')
          .updateMask(mean.select('years_window').gte(MIN_YEARS)));
      annual.forEach(function (c) { out = out.addBands(c); });
    }
    // NDVI bands are stored as integers (x 10,000); counts are stored as they are.
    var scaled = out.select('ndvi_.*').multiply(10000).round()
      .addBands(out.select('(n|years)_.*')).toInt16();
    exportImage(scaled, 'ndvi_' + key + '_' + HARMONIZATION, -32768);
    if (HARMONIZATION === 'local') {
      Map.addLayer(mean.select(0), {min: 0, max: 0.9, palette: ['white', 'yellow', 'green']},
        'NDVI ' + key, false);
    }
  });
  Map.centerObject(AOI, 9);
}

// ---------------------------------------------------------------- STEP 3
// STEP 3: one band per year (class_1998 ... class_2024), 0 = no data, on the MapBiomas grid (degrees).
function exportMapbiomas() {
  // Exported on its own grid (no resampling); areas are computed later from the pixel latitude.
  var name = 'mapbiomas_c' + MAPBIOMAS_COLLECTION + '_' + LULC_YEARS[0] + '_' + LULC_YEARS[1];
  var img = lulc(LULC_YEARS[0], LULC_YEARS[1]).unmask(0).clip(AOI).toUint8();
  mapbiomas().filter(ee.Filter.eq('year', LULC_YEARS[1])).first().select('classification')
    .projection().evaluate(function (p, error) {
      if (error) throw new Error('MapBiomas collection ' + MAPBIOMAS_COLLECTION + ' not found: ' + error);
      Export.image.toDrive({
        image: img, description: name, fileNamePrefix: name, folder: DRIVE_FOLDER,
        region: AOI, crs: p.crs, crsTransform: p.transform, maxPixels: 1e10
      });
    });
}

// ---------------------------------------------------------------- STEP 4 (discarded design, kept for the record)
function pairs1day() {
  var l7 = scenes('L7', '2013-01-01', '2017-01-02').map(reflectance('L7'));
  var l8 = scenes('L8', '2013-01-01', '2017-01-01').map(reflectance('L8'));
  var stable = sameClass(2013, 2016);
  var invariant = sameClass(LULC_YEARS[0], LULC_YEARS[1]).unmask(0).rename('invariant');
  var extra = lulc(2015, 2015).rename('class').addBands(invariant);
  var days = l8.aggregate_array('system:time_start')
    .map(function (t) { return ee.Date(t).format('YYYY-MM-dd'); }).distinct();

  var samples = ee.FeatureCollection([-1, 0, 1].map(function (offset) {
    var dated = ee.FeatureCollection(days.map(function (d) {
      var day8 = ee.Date(d);
      var day7 = day8.advance(offset, 'day');
      return ee.Feature(null, {
        d8: d, d7: day7.format('YYYY-MM-dd'),
        n7: l7.filterDate(day7, day7.advance(1, 'day')).size()
      });
    })).filter(ee.Filter.gt('n7', 0));
    return dated.map(function (f) {
      var day8 = ee.Date(f.get('d8'));
      var day7 = ee.Date(f.get('d7'));
      var img = l7.filterDate(day7, day7.advance(1, 'day')).mosaic().rename(['red7', 'nir7'])
        .addBands(l8.filterDate(day8, day8.advance(1, 'day')).mosaic().rename(['red8', 'nir8']))
        .updateMask(stable).addBands(extra);
      return img.sample({
        region: AOI, projection: ee.Projection(CRS, TRANSFORM), numPixels: 50000, seed: 2026,
        dropNulls: true, tileScale: 4
      }).map(function (s) { return s.set({date_l7: f.get('d7'), date_l8: f.get('d8')}); });
    }).flatten();
  })).flatten();
  exportTable(samples, 'pairs_l7_l8_2013_2016',
    ['date_l7', 'date_l8', 'red7', 'nir7', 'red8', 'nir8', 'class', 'invariant']);
}

// ---------------------------------------------------------------- STEP 5 (test TM x ETM+)
// STEP 5: same design as STEP 1, with Landsat-5 in place of Landsat-8 and the periods 1999-2002 and
// 2008-2011, to test whether TM and ETM+ can share the same coefficients.
function pairsTM() {
  var grid = ee.Projection(CRS, TRANSFORM);
  var points = lulc(2015, 2015).rename('class').updateMask(sameClass(LULC_YEARS[0], LULC_YEARS[1]))
    .sampleRegions({
      collection: ee.FeatureCollection.randomPoints(AOI, 4500, 2026),
      scale: 30, projection: grid, geometries: true
    });
  var empty = ee.Image.constant([0, 0]).toFloat().rename(['red', 'nir']).selfMask();
  var parts = [];
  [[1999, 2002], [2008, 2011]].forEach(function (p) {
    var l7 = scenes('L7', p[0] + '-01-01', (p[1] + 1) + '-01-10');
    var l5 = scenes('L5', p[0] + '-01-01', (p[1] + 1) + '-01-01')
      .filter(ee.Filter.inList('WRS_PATH', [218, 219]));
    [-8, 8].forEach(function (offset) {
      parts.push(ee.FeatureCollection(l5.map(function (img5) {
        var day7 = img5.date().advance(offset, 'day');
        var same = l7.filter(ee.Filter.eq('WRS_PATH', img5.get('WRS_PATH')))
          .filter(ee.Filter.eq('WRS_ROW', img5.get('WRS_ROW')))
          .filterDate(day7.advance(-1, 'day'), day7.advance(1, 'day'))
          .map(reflectance('L7')).map(function (i) { return ee.Image(i).toFloat(); });
        return same.merge(ee.ImageCollection([empty])).mosaic().rename(['red7', 'nir7'])
          .addBands(ee.Image(reflectance('L5')(img5)).toFloat().rename(['red5', 'nir5']))
          .multiply(10000).round().toInt16()
          .sampleRegions({
            collection: points.filterBounds(img5.geometry()), scale: 30, projection: grid,
            properties: ['class'], geometries: false
          }).map(function (f) {
            return f.set({off: offset, date_l5: img5.date().format('YYYYMMdd'),
              path: img5.get('WRS_PATH'), row: img5.get('WRS_ROW')});
          });
      })).flatten());
    });
  });
  exportTable(ee.FeatureCollection(parts).flatten(), 'pairs_l5_l7_8days',
    ['off', 'date_l5', 'path', 'row', 'red7', 'nir7', 'red5', 'nir5', 'class']);
}

// Run the function chosen in STEP (0 to 5).
[inventory, pairs, ndvi, exportMapbiomas, pairs1day, pairsTM][STEP]();
