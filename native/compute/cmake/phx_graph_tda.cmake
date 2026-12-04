# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#
# Layer 1 (Graph & TDA) Part A: exact sparse TDA reduction/homology, complexes,
# diagram distances, Einstein contraction path planning, hypergraph contraction
# & auto-slicing, and PGM elimination / junction-tree planning.

list(APPEND PHX_GRAPH_TDA_SOURCES
  src/graph_tda/tda_reduction.cpp
  src/graph_tda/tda_complex_distance.cpp
  src/graph_tda/contraction_treewidth.cpp
)

list(APPEND PHX_GRAPH_TDA_HEADERS
  include/phx_graph_tda.h
)

list(APPEND PHX_GRAPH_TDA_TESTS
  test_graph_tda
)
