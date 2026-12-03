# kernels.iq package - the grid IQ decoders (2026-12-02),
# plus the IQ4_XS decoder (2026-12-02 follow-on).
#
# One job per file:
#   tables.mojo     the codebook tables (the grids, the
#                   sign tables, and the kvalues_iq4nl
#                   scalar codebook), loaded from the data
#                   files in tables/ and validated by name
#                   (IqTables, load_iq_tables).
#   common.mojo     shared helpers (f16 conversion, byte
#                   readers, the decode shape guard).
#   decode_iq2.mojo IQ2_XXS, IQ2_XS, IQ2_S row decoders.
#   decode_iq3.mojo IQ3_XXS, IQ3_S row decoders.
#   decode_iq1.mojo IQ1_S, IQ1_M row decoders.
#   decode_iq4.mojo IQ4_XS row decoder (scalar codebook,
#                   split scale packing).
#   tables/         the table data files + manifest.tsv,
#                   made by extract_tables.py.
#
# Import the module files directly (from kernels.iq.tables
# import ...), the pattern the config package uses.
