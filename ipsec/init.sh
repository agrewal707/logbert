file="output"
if [ -e $file ]
then
  echo "$file exists"
else
  mkdir -p $file
fi
