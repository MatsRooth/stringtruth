cut -d' ' -f2- lexicon.txt \
| tr ' ' '\n' \
| sort -u
