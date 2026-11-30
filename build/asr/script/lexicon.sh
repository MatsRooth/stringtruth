awk '{
  printf "%s", $0
  w = toupper($0)
  for (i=1; i<=length(w); i++) printf " %s", substr(w,i,1)
  printf "\n"
}' vocab.txt > lexicon.txt
