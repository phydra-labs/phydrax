# Astrodynamics API

::: phydrax.applications.astrodynamics
    options:
      members: true
      show_root_heading: true

## CCSDS KVN parsing

`parse_ccsds_kvn` accepts metadata blocks delimited by `META_START` and
`META_STOP`. Whitespace-separated data records follow a closed metadata block.
A subsequent `META_START` begins another metadata block, not another data
record. Nested starts, unmatched stops, unclosed blocks, and bare records inside
metadata raise `ValueError` with a source line number.

The parser collects metadata, data records, comments, and unknown key/value
extensions in encounter order within each field. The result is flat: it does
not retain the association between a metadata block and its data records.
Markerless key/value messages such as OPM, APM, and CDM remain supported. This
parser does not validate the full per-product CCSDS grammar.
