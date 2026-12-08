# Glossary

The words tart-msv4 uses for TART's data and how they map onto a Measurement Set v4. Use them in code, docs
and messages.

## Language

### Time

**Snapshot**:
The correlations of every baseline at a single timestamp. One snapshot is one MSv4 `time` sample.
_Avoid_: frame (reserved for coordinate frames), dump, integration

**File**:
One TART HDF5 file: roughly a minute of consecutive snapshots plus one calibration snapshot.
_Avoid_: chunk

**Scan**:
The snapshots of one file. Scan and file are one-to-one.

**Observation**:
A time-ordered set of files that share one telescope configuration (site, antenna layout, baselines,
frequency). An observation is one MSv4 partition. Small recalibrations of antenna positions between files do
not start a new observation.
_Avoid_: run, session

### Sky

**Field**:
The phase centre of one snapshot: the direction of the site's zenith at that instant. TART does not track or
fringe-stop, so every snapshot is its own field.
_Avoid_: pointing

### Array

**Baseline**:
An ordered antenna pair (antenna 1, antenna 2) with antenna 1 < antenna 2. Its UVW is
position(antenna 1) − position(antenna 2).

**Calibration snapshot**:
The per-antenna complex gains and antenna positions that TART's own calibration recorded in a file. Both may
change from file to file within an observation.
_Avoid_: gain snapshot, gain table

**Dead antenna**:
An antenna whose gain amplitude in a file's calibration snapshot is zero or not a finite number. Every
baseline it touches is unusable for that file's snapshots.
_Avoid_: flagged antenna
