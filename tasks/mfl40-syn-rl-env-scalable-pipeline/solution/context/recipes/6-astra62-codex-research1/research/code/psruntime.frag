% Private procedures, no external resources. Aggregates are treated as immutable values.
/f_arr { type /arraytype eq } bind def
/f_obj { type /dicttype eq } bind def
/f_string { type /stringtype eq } bind def
/f_idx { 4 dict begin /k exch def /a exch def
 a f_obj { a k get } { k 0 lt { /k k a length add def } if
 a f_string { a k 1 getinterval } { a k get } ifelse } ifelse end } bind def
/f_cat { 5 dict begin /b exch def /a exch def /n a length b length add def
 /z a f_string {n string} {n array} ifelse def z 0 a putinterval z a length b putinterval z end } bind def
/f_add { 2 copy pop dup f_arr exch f_string or { f_cat } { add } ifelse } bind def
/f_truth { dup type dup /nulltype eq {pop pop false} {
 dup /booleantype eq {pop} { dup /integertype eq exch /realtype eq or {0 ne} {length 0 ne} ifelse } ifelse } ifelse } bind def
/f_equal { 10 dict begin /b exch def /a exch def /yes true def
 a type b type ne {/yes false def} {a f_arr {
 a length b length ne {/yes false def} {0 1 a length 1 sub { /i exch def a i get b i get f_equal not {/yes false def exit} if } for} ifelse
 } {a f_obj { a length b length ne {/yes false def} {a { /v exch def /k exch def b k known not {/yes false def exit} if v b k get f_equal not {/yes false def exit} if } forall} ifelse
 } {/yes a b eq def} ifelse} ifelse} ifelse yes end } bind def
/f_less { 8 dict begin /b exch def /a exch def a f_arr { /r a length b length lt def
 0 1 a length b length 2 copy gt {exch} if pop 1 sub {/i exch def a i get b i get 2 copy f_equal {pop pop} {/r 3 1 roll f_less def exit} ifelse} for r
 } {a b lt} ifelse end } bind def
/f_sort { 8 dict begin dup length array copy /a exch def
 1 1 a length 1 sub {/i exch def /v a i get def /j i def
 {j 0 le {exit} if v a j 1 sub get f_less not {exit} if a j a j 1 sub get put /j j 1 sub def} loop a j v put} for a end } bind def
/f_keys { 4 dict begin /d exch def [d {pop dup type /nametype eq {dup length string cvs} if} forall] f_sort end } bind def
/f_vals { 3 dict begin /d exch def [d f_keys {d exch get} forall] end } bind def
/f_in { 8 dict begin /b exch def /a exch def b f_obj {b a known} { b f_string {b a search {pop pop pop true} {pop false} ifelse} {
 /r false def b {a f_equal {/r true def exit} if} forall r } ifelse} ifelse end } bind def
/f_get { 5 dict begin /z exch def /k exch def /d exch def d k known {d k get} {z} ifelse end } bind def
/f_min { dup 0 get exch {2 copy exch f_less {exch} if pop} forall } bind def
/f_max { dup 0 get exch {2 copy f_less {exch} if pop} forall } bind def
/f_set { 8 dict begin /x exch def /k exch def /a exch def
 a f_obj {a maxlength 1 add dict a exch copy /n exch def} {a length array a exch copy /n exch def k 0 lt {/k k a length add def} if} ifelse
 n k x put n end } bind def
/f_remove { 8 dict begin /k exch def /a exch def a f_obj {
 a maxlength dict a exch copy dup k undef
 } {k 0 lt {/k k a length add def} if a 0 k getinterval a k 1 add a length k sub 1 sub getinterval f_cat} ifelse end } bind def
/f_patch { 12 dict begin /how exch def /v exch def /path exch def /a exch def
 path length 0 eq { how /append eq {a [v] f_cat} {v} ifelse } {
 /k path 0 get def /tail path 1 path length 1 sub getinterval def
 how /delete eq tail length 0 eq and {a k f_remove} {
 tail length 0 eq how /set eq and {a k v f_set} {
 a k a k f_idx tail v how f_patch f_set} ifelse} ifelse} ifelse end } bind def
/f_floordiv { 5 dict begin /b exch def /a exch def a b idiv a b mod 0 ne a 0 lt b 0 lt xor and {1 sub} if end } bind def
/f_mod { 5 dict begin /b exch def /a exch def a a b f_floordiv b mul sub end } bind def
/f_item { 4 dict begin /i exch def /a exch def a f_obj {a f_keys i get} {a i f_idx} ifelse end } bind def
/f_bound { 3 dict begin /n exch def /i exch def i 0 lt {/i n i add def} if i 0 lt {0} {i n gt {n} {i} ifelse} ifelse end } bind def
/f_slice { 6 dict begin /h exch def /l exch def /a exch def /n a length def
 /l l null eq {0} {l n f_bound} ifelse def /h h null eq {n} {h n f_bound} ifelse def a l h l sub dup 0 lt {pop 0} if getinterval end } bind def
/f_insert { 5 dict begin /v exch def /i exch def /a exch def /k i a length f_bound def a 0 k getinterval [v] f_cat a k a length k sub getinterval f_cat end } bind def
/f_rev { 5 dict begin /a exch def [a length 1 sub -1 0 {a exch f_idx} for] end } bind def
/f_unique { 5 dict begin /a exch def /b [] def a {/v exch def v b f_in not {/b b [v] f_cat def} if} forall b end } bind def
/f_split { 6 dict begin /sep exch def /s exch def [ {s sep search { /h exch def pop /s exch def h } {exit} ifelse} loop] end } bind def
/f_join { 5 dict begin /a exch def /sep exch def /st () def /first true def a {/v exch def /st st first {()} {sep} ifelse f_cat v f_cat def /first false def} forall st end } bind def
/f_seqmul { 5 dict begin /b exch def /a exch def a type /integertype eq b type /integertype eq and {a b mul} {
 a type /integertype eq {/n a def /z b def} {/n b def /z a def} ifelse z f_string {()} {[]} ifelse n 0 gt {n {z f_cat} repeat} if } ifelse end } bind def
