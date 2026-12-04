# Image2GPS Dataset Design

## Goal

Build a reproducible dataset of geotagged, upright campus photographs for Group 142928, with validated metadata and location-grouped train, validation, and test splits.

## Scope

The dataset covers walkway photographs inside the assignment region bounded by 33rd Street, 34th Street, Walnut Street, and Spruce Street. Team-captured photographs are the primary data source. Course starter photographs may be incorporated if their provenance and labels are preserved. Online imagery is excluded unless course staff explicitly approve its source and licensing.

## Collection Protocol

Two collectors divide the region into non-overlapping western and eastern sections. Each collector visits 30–40 walkway locations spaced approximately 8–15 meters apart. At each location, the collector stands still and takes eight upright, unzoomed JPEG photographs while rotating through different viewing directions.

Collectors must enable camera location access, configure iPhones to use Most Compatible format, and verify that the first photograph contains GPS metadata before continuing. Original files must be uploaded directly without passing through messaging or social-media applications.

The target is at least 60 locations and 480 valid photographs. Collectors retain all original files even when a photograph appears unsuitable.

## Input Layout

Original images are placed in:

```text
data/raw/<collector_name>/
```

Filenames do not encode labels. Collector identity is derived from the containing directory.

## Metadata Extraction

The extraction process reads each JPEG with Pillow and records:

- Relative image path
- Latitude in decimal degrees
- Longitude in decimal degrees
- Capture timestamp when available
- Width and height
- Collector name
- File hash

GPS values are converted from EXIF degrees, minutes, and seconds to signed decimal degrees using the latitude and longitude reference fields.

## Validation

An image is excluded from the clean metadata when it:

- Cannot be decoded
- Has no valid GPS latitude or longitude
- Has coordinates outside the configured assignment boundary
- Duplicates the bytes of another image
- Has zero width or height

The pipeline records every exclusion and its reason in a review CSV. It never deletes or modifies original images.

The assignment boundary is stored in one configuration file. Its exact numeric latitude and longitude limits must be confirmed from a map before field data is accepted.

## Location Grouping

Valid images from each collector are grouped by geographic proximity. Images within five meters of an existing group center are assigned to that location. Group centers are updated using the mean latitude and longitude of their assigned images.

The generated location identifiers are deterministic for the same ordered metadata. The review report flags groups with fewer than six or more than ten images so the team can inspect incomplete collections and accidental merges.

## Dataset Splitting

Locations, not individual images, are divided deterministically using Group ID 142928 as the random seed:

- 70 percent training
- 15 percent validation
- 15 percent internal test

Every image from one location remains in one split. The splitter verifies that no location identifier or file hash appears in multiple splits.

## Outputs

The pipeline produces:

```text
data/processed/metadata.csv
data/processed/train.csv
data/processed/validation.csv
data/processed/test.csv
data/reports/rejected_images.csv
data/reports/location_summary.csv
data/reports/dataset_summary.json
```

Model-facing CSV files include `image_path`, `latitude`, `longitude`, `location_id`, and `collector`. Image paths are relative to the project root.

## Interfaces

The command-line workflow has separate commands for extraction, validation/grouping, and splitting, plus one command that runs the entire pipeline. Each stage fails with a nonzero exit status for missing input directories, invalid configuration, or an empty valid dataset.

Core functions remain independently testable:

- EXIF rational values to decimal GPS conversion
- Haversine distance calculation
- Assignment-boundary validation
- Duplicate detection
- Proximity grouping
- Deterministic grouped splitting
- Leakage checks

## Testing

Automated tests create temporary JPEG fixtures with controlled metadata where practical and use direct metadata values for grouping and split tests. Tests cover north/south/east/west coordinate signs, missing GPS, out-of-bounds coordinates, duplicate hashes, five-meter grouping behavior, deterministic splits, and absence of location leakage.

## Operational Responsibilities

The remote team member owns the ingestion pipeline, validation reports, dataset versioning, split generation, experiment log, and report-ready dataset statistics. Campus collectors own image capture and direct upload of original JPEG files. All team members review rejected files and suspicious location groups before the dataset version is frozen.

## Acceptance Criteria

- At least 480 valid JPEG photographs across at least 60 location groups
- All accepted coordinates inside the confirmed assignment boundary
- No duplicate file hashes in accepted metadata
- No location leakage among train, validation, and test
- Every accepted image path resolves to a readable 224-by-224-compatible source image
- Re-running the pipeline on unchanged inputs produces identical CSV splits
