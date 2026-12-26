// Core preprocessing functions from the Phase7A workflow.
// This is a method excerpt: supply a valid ee.Geometry and seasonal dates.
// Export the resulting bands with crs: 'EPSG:32651', scale: 10.
// No study-window geometry, asset paths, or export tasks are included.

var spectralBands = [
  'B2',
  'B3',
  'B4',
  'B5',
  'B6',
  'B7',
  'B8',
  'B8A',
  'B11',
  'B12'
];

var featureBandNames = [
  'B2',
  'B3',
  'B4',
  'B5',
  'B6',
  'B7',
  'B8',
  'B8A',
  'B11',
  'B12',
  'NDVI',
  'BSI',
  'NDMI'
];


// ============================================================
// 6. CLOUD AND SHADOW MASKING
// ============================================================
//
// Keep SCL:
// 4 = Vegetation
// 5 = Bare soils
// 6 = Water
// 7 = Unclassified
//
// Exclude:
// 0, 1, 2, 3, 8, 9, 10, 11
//
// The processing rules match Phase 5J.
// ============================================================

function maskS2(image) {

  var scl = image.select('SCL');

  var valid = scl.eq(4)
    .or(scl.eq(5))
    .or(scl.eq(6))
    .or(scl.eq(7));

  var bands = image
    .select(spectralBands)
    .updateMask(valid)
    .multiply(0.0001);

  return bands.copyProperties(
    image,
    ['system:time_start']
  );

}


// ============================================================
// 7. BUILD SEASONAL COMPOSITE
// ============================================================

function buildSeason(geometry, startDate, endDate) {

  // ----------------------------------------------------------
  // 7.1 Load Sentinel-2 collection
  // ----------------------------------------------------------

  var collection = ee.ImageCollection(
    'COPERNICUS/S2_SR_HARMONIZED'
  )
    .filterBounds(geometry)
    .filterDate(startDate, endDate)
    .filter(
      ee.Filter.lt(
        'CLOUDY_PIXEL_PERCENTAGE',
        80
      )
    )
    .map(maskS2);


  // ----------------------------------------------------------
  // 7.2 Seasonal median reflectance
  // ----------------------------------------------------------

  var composite = collection
    .median()
    .select(spectralBands);


  // ----------------------------------------------------------
  // 7.3 NDVI
  // ----------------------------------------------------------

  var ndvi = composite
    .normalizedDifference([
      'B8',
      'B4'
    ])
    .rename('NDVI');


  // ----------------------------------------------------------
  // 7.4 BSI
  // ----------------------------------------------------------

  var bsi = composite.expression(
    '((swir + red) - (nir + blue)) / ' +
    '((swir + red) + (nir + blue))',
    {
      swir: composite.select('B11'),
      red: composite.select('B4'),
      nir: composite.select('B8'),
      blue: composite.select('B2')
    }
  )
    .rename('BSI');


  // ----------------------------------------------------------
  // 7.5 NDMI
  // ----------------------------------------------------------

  var ndmi = composite
    .normalizedDifference([
      'B8',
      'B11'
    ])
    .rename('NDMI');


  // ----------------------------------------------------------
  // 7.6 Combine 13 features
  // ----------------------------------------------------------

  var features = composite
    .addBands(ndvi)
    .addBands(bsi)
    .addBands(ndmi)
    .select(featureBandNames)
    .toFloat()
    .clip(geometry);


  // ----------------------------------------------------------
  // 7.7 Count valid observations
  // ----------------------------------------------------------

  var validObs = collection
    .select('B2')
    .count()
    .rename('ValidObs')
    .unmask(0)
    .toUint16()
    .clip(geometry);


  return {
    features: features,
    validObs: validObs,
    count: collection.size()
  };

}
