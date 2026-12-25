// Test: window NDVI with Landsat-7 only, against Landsat-5+7. Paste after
// landsat_mapbiomas_export.js, without its last line. Mean NDVI of the pixels whose MapBiomas
// class never changed in 1998-2024, by class, at 30 m.
// Same local Landsat-7 -> Landsat-8 coefficients as the main export.
var coef = LOCAL;
// "stable" = MapBiomas class of the pixels whose class never changed in 1998-2024; pixels that
// changed get 0, so they form a group of their own in the table.
var stable = lulc(2015, 2015).rename('class').updateMask(sameClass(LULC_YEARS[0], LULC_YEARS[1]))
  .unmask(0).toInt();
// For each window, with and without Landsat-5: the window NDVI (masked pixels -> 0) and a band that
// is 1 where the NDVI is valid. Mean(sum) / mean(valid) per class = mean NDVI of the valid pixels.
var bands = [];
[['W2000', ['L5', 'L7']], ['W2000', ['L7']], ['W2010', ['L5', 'L7']], ['W2010', ['L7']]].forEach(function (c) {
  var w = WINDOWS[c[0]];
  var all = ndviCollection(c[1], w.years[0] + '-01-01', (w.years[1] + 1) + '-01-01', coef);
  var annual = years(w).map(function (y) {
    return composite(all.filterDate(y + '-01-01', (y + 1) + '-01-01'), String(y));
  });
  var m = windowMean(annual.map(function (a) { return a.select(0); }), 'window').select(0);
  var name = c[0] + '_' + c[1].join('');
  bands.push(m.unmask(0).toFloat().rename('sum_' + name), m.mask().toFloat().rename('valid_' + name));
});
var img = ee.Image.cat(bands);
var names = ['W2000_L5L7', 'W2000_L7', 'W2010_L5L7', 'W2010_L7'];
// Mean of the 8 bands for each class (band 8 = class), on the 30 m grid of the export.
var groups = ee.List(img.addBands(stable).reduceRegion({
  reducer: ee.Reducer.mean().repeat(8).group({groupField: 8, groupName: 'class'}),
  geometry: AOI, crs: CRS, crsTransform: TRANSFORM, maxPixels: 1e10, tileScale: 4
}).get('groups'));
// One row per class: mean NDVI of each variant (max(1e-9) avoids division by zero) and the valid share.
var table = ee.FeatureCollection(groups.map(function (g) {
  g = ee.Dictionary(g);
  var v = ee.List(g.get('mean'));
  var out = {'class': g.get('class')};
  names.forEach(function (n, i) {
    out['ndvi_' + n] = ee.Number(v.get(2 * i)).divide(ee.Number(v.get(2 * i + 1)).max(1e-9));
    out['valid_' + n] = v.get(2 * i + 1);
  });
  return ee.Feature(null, out);
}));
exportTable(table, 'test_l7_only_by_class', ['class'].concat(
  names.map(function (n) { return 'ndvi_' + n; }), names.map(function (n) { return 'valid_' + n; })));
