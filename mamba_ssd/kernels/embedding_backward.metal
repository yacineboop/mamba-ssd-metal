const uint begin=tid/WIDTH, channel=tid%WIDTH;
if (begin>=COUNT) return;
const long token=Sorted[begin];
if (begin>0 && Sorted[begin-1]==token) return;
float total=0.0f, correction=0.0f;
for (uint j=begin;j<COUNT && Sorted[j]==token;++j) {
    float value=DY[uint(Order[j])*WIDTH+channel];
    float next=total+value;
    correction+=abs(total)>=abs(value) ? (total-next)+value : (value-next)+total;
    total=next;
}
DW[uint(token)*WIDTH+channel]=total+correction;
