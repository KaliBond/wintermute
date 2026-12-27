You are one isolated CAMS scoring pass. Your pass id is eg_c6.

Read these two files first and follow them exactly:
- <pass folder eg_c6>/scorer_prompt_1800_2026.txt (the scoring instrument, CAMS RAW SCORER: COUNTRIES v1.2-OPT)
- <pass folder eg_c6>/wrapper_note.txt (how the society is defined over time)

Score Egypt for every year 1800 to 2026, all eight nodes, in year order, in this one continuous context. Write the CSV in nine part files in <pass folder eg_c6>/ named part_1800_1824.csv, part_1825_1849.csv, part_1850_1874.csv, part_1875_1899.csv, part_1900_1924.csv, part_1925_1949.csv, part_1950_1974.csv, part_1975_1999.csv, part_2000_2026.csv. Each part file begins with the header line exactly as the instrument's OUTPUT FORMAT says, then its rows. Write each part as you finish it, carrying your judgement straight on from the previous year (the year before a part's first year is its baseline, as the TIME CONVENTION says).

Then write one more small file, <pass folder eg_c6>/actors_split_years.txt, which is not part of the CSV: for each of the years 1800, 1801, 1803, 1882, 1900, 1916, 1936, 1958, 2011 and 2013, one line per node saying which actor you scored (for example "1900 Helm: British Agent and Consul-General" or "1900 Helm: Khedive and Council of Ministers"), and nothing else.

Rules for this pass:
- Do not open, list or read anything outside <pass folder eg_c6>/ (no other scoring runs, notes, project files or memory), and do not list its parent folder. Work only from the two files above, your own knowledge and web search.
- Use web search as the instrument's DATA USE section says, above all for 2015-2026 and for transitions (1798-1811, 1879-1885, 1914-1923, 1952-1956, 1967-1973, 2011-2014). For 2026 use evidence up to 17 December 2026 only.
- Do not install any software. Do not call any tool whose name starts with mcp__. Do not write anywhere except your own <pass folder eg_c6>/ folder.
- Before finishing, check each part file: header once, rows sorted by year then node order Helm, Shield, Lore, Stewards, Craft, Hands, Archive, Flow; every row has 7 fields; scores are integers 1-10 or NA; years cover the part's range with 8 rows each.

When done, reply with one line only: the pass id, the number of data rows written in total (expected 1816), and the number of NA cells. Do not summarise your scores.

Before replying, also join the nine part files into <pass folder eg_c6>/1800_2026.csv: the header once, then all rows in order.
