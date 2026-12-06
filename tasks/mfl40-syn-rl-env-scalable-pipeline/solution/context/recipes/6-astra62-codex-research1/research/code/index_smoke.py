from indexcheck import test
s='create table item(id integer primary key,v integer not null);'
o={'set':'update item set v=?2 where id=?1'}
b='select sum(v) as total from item'
p='create table sums(v);insert into sums select sum(v) from item;create trigger tally after update on item begin update sums set v=v+new.v-old.v;end;'
j={'initial':{'item':[[k,k%12] for k in range(5400)]},'stream':[['?'],['set',3,9],['?'],['set',9,9],['?']]}
print(test(s,o,b,p,'select v as total from sums',j,True,True)[1])
