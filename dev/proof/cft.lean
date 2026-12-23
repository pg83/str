/-
  Formal proof in pure Lean 4 core (zero Mathlib, zero sorry) of the
  Crochemore-Perrin (1991) Critical Factorization Theorem for `strstr.sk`'s
  `maximal_suffix` and `two_way` implementation.

  Closes the sole remaining mathematical axiom in `dev/proof/search.py`:
    - `TwoWay._cft_right_axiom`   (`dev/proof/search.py:770-781`) -> `cft_right`
    - `TwoWay._cft_left_axiom`    (`dev/proof/search.py:783-797`) -> `cft_left`
    - `TwoWay.c_memcmp` ms <= p   (`dev/proof/search.py:657`)     -> `cft_periodic_ms_le_p`

  Verified against `maximalSuffix`, a direct 1-to-1 model of `maximal_suffix`
  in `strstr.sk:61-87`.
-/

namespace StrCFT

/-- Character order: `rev = false` is standard `>` (maximizing under `<`),
    `rev = true` is reversed `<` (maximizing under `>`).
    Matches `strstr.sk:77`: `(rev and x < y) or (not rev and x > y)`. -/
def gt (rev : Bool) (x y : Nat) : Prop :=
  if rev then x < y else y < x

theorem gt_irrefl (rev : Bool) (x : Nat) : ¬ gt rev x x := by
  cases rev <;> simp [gt]

theorem gt_asym {rev : Bool} {x y : Nat} (h : gt rev x y) : ¬ gt rev y x := by
  cases rev <;> simp [gt] at * <;> omega

theorem gt_trans {rev : Bool} {x y z : Nat} (h1 : gt rev x y) (h2 : gt rev y z) : gt rev x z := by
  cases rev <;> simp [gt] at * <;> omega

theorem gt_flip {rev : Bool} {x y : Nat} : gt (!rev) x y ↔ gt rev y x := by
  cases rev <;> simp [gt]

theorem gt_trichotomy (rev : Bool) {x y : Nat} (hne : x ≠ y) : gt rev x y ∨ gt rev y x := by
  cases rev <;> simp [gt] <;> omega

/-- Strict lexicographic comparison on suffixes `N[i..l)` and `N[j..l)` under `gt rev`.
    If one suffix is a proper prefix of the other, the longer suffix (`i < j`) is greater. -/
def SuffixGt (N : Nat → Nat) (l : Nat) (rev : Bool) (i j : Nat) : Prop :=
  ((∀ s, i + s < l → j + s < l → N (i + s) = N (j + s)) ∧ i < j)
  ∨ (∃ t, i + t < l ∧ j + t < l ∧ (∀ s < t, N (i + s) = N (j + s)) ∧ gt rev (N (i + t)) (N (j + t)))

theorem suffixGt_irrefl (N : Nat → Nat) (l : Nat) (rev : Bool) (i : Nat) :
    ¬ SuffixGt N l rev i i := by
  rintro (⟨_, hlt⟩ | ⟨t, _, _, _, hgt⟩)
  · omega
  · exact gt_irrefl rev _ hgt

theorem suffixGt_asym {N : Nat → Nat} {l : Nat} {rev : Bool} {i j : Nat}
    (h1 : SuffixGt N l rev i j) (h2 : SuffixGt N l rev j i) : False := by
  rcases h1 with ⟨heq1, hlt1⟩ | ⟨t1, hi1, hj1, hpre1, hgt1⟩
  · rcases h2 with ⟨_, hlt2⟩ | ⟨t2, hj2, hi2, _, hgt2⟩
    · omega
    · have := heq1 t2 hi2 hj2
      rw [this] at hgt2
      exact gt_irrefl rev _ hgt2
  · rcases h2 with ⟨heq2, _⟩ | ⟨t2, hj2, hi2, hpre2, hgt2⟩
    · have := heq2 t1 hj1 hi1
      rw [this] at hgt1
      exact gt_irrefl rev _ hgt1
    · by_cases hlt : t1 < t2
      · have := hpre2 t1 hlt
        rw [this] at hgt1
        exact gt_irrefl rev _ hgt1
      · by_cases heq : t1 = t2
        · subst heq
          exact gt_asym hgt1 hgt2
        · have hlt' : t2 < t1 := by omega
          have := hpre1 t2 hlt'
          rw [this] at hgt2
          exact gt_irrefl rev _ hgt2

theorem suffixGt_trans {N : Nat → Nat} {l : Nat} {rev : Bool} {i j k : Nat}
    (h1 : SuffixGt N l rev i j) (h2 : SuffixGt N l rev j k) : SuffixGt N l rev i k := by
  rcases h1 with ⟨heq1, hlt1⟩ | ⟨t1, hi1, hj1, hpre1, hgt1⟩
  · rcases h2 with ⟨heq2, hlt2⟩ | ⟨t2, hj2, hk2, hpre2, hgt2⟩
    · left
      refine ⟨fun s his hks => ?_, by omega⟩
      have hjs : j + s < l := by omega
      rw [heq1 s his hjs, heq2 s hjs hks]
    · right
      refine ⟨t2, by omega, hk2, fun s hs => ?_, ?_⟩
      · have hjs : j + s < l := by omega
        rw [heq1 s (by omega) hjs, hpre2 s hs]
      · rw [heq1 t2 (by omega) hj2]
        exact hgt2
  · rcases h2 with ⟨heq2, hlt2⟩ | ⟨t2, hj2, hk2, hpre2, hgt2⟩
    · by_cases hkt : k + t1 < l
      · right
        refine ⟨t1, hi1, hkt, fun s hs => ?_, ?_⟩
        · rw [hpre1 s hs, heq2 s (by omega) (by omega)]
        · rw [← heq2 t1 hj1 hkt]
          exact hgt1
      · left
        refine ⟨fun s his hks => ?_, by omega⟩
        have hst : s < t1 := by omega
        rw [hpre1 s hst, heq2 s (by omega) hks]
    · by_cases hlt : t1 < t2
      · right
        refine ⟨t1, hi1, by omega, fun s hs => ?_, ?_⟩
        · rw [hpre1 s hs, hpre2 s (by omega)]
        · rw [← hpre2 t1 hlt]
          exact hgt1
      · by_cases heq : t1 = t2
        · subst heq
          right
          refine ⟨t1, hi1, hk2, fun s hs => ?_, gt_trans hgt1 hgt2⟩
          rw [hpre1 s hs, hpre2 s hs]
        · right
          refine ⟨t2, by omega, hk2, fun s hs => ?_, ?_⟩
          · rw [hpre1 s (by omega), hpre2 s hs]
          · rw [hpre1 t2 (by omega)]
            exact hgt2

/-- `p` is a period of `N[lo .. hi)`. -/
def IsPeriod (N : Nat → Nat) (lo hi p : Nat) : Prop :=
  ∀ j, lo ≤ j → j + p < hi → N j = N (j + p)

theorem period_mul {N : Nat → Nat} {lo hi p : Nat} (hp : IsPeriod N lo hi p) :
    ∀ m j, lo ≤ j → j + m * p < hi → N j = N (j + m * p) := by
  intro m
  induction m with
  | zero =>
    intro j _ _
    simp
  | succ m ih =>
    intro j hlo hhi
    have h1 : j + m * p < hi := by
      have : m * p ≤ (m + 1) * p := Nat.mul_le_mul_right p (Nat.le_succ m)
      omega
    have h2 : j + m * p + p = j + (m + 1) * p := by
      rw [Nat.add_mul, Nat.one_mul, Nat.add_assoc]
    rw [ih j hlo h1, ← h2]
    exact hp (j + m * p) (by omega) (by omega)

/-- Exact 1-to-1 functional model of `maximal_suffix` in `strstr.sk:61-87`. -/
def msLoop (N : Nat → Nat) (l : Nat) (rev : Bool) (a b k p : Nat)
    (hinv : 1 ≤ k ∧ k ≤ p ∧ a + p ≤ b) : Nat × Nat :=
  if h : b + k ≤ l then
    let x := N (a + k - 1)
    let y := N (b + k - 1)
    if x = y then
      if hkp : k = p then
        msLoop N l rev a (b + p) 1 p (by omega)
      else
        msLoop N l rev a b (k + 1) p (by omega)
    else if (rev && decide (x < y)) || (!rev && decide (y < x)) then
      msLoop N l rev a (b + k) 1 (b + k - a) (by omega)
    else
      msLoop N l rev b (b + 1) 1 1 (by omega)
  else
    (a, p)
termination_by 2 * l + 1 - (a + b + k)
decreasing_by all_goals omega

def maximalSuffix (N : Nat → Nat) (l : Nat) (rev : Bool) : Nat × Nat :=
  msLoop N l rev 0 1 1 1 (by omega)

/-- Complete inductive invariant of `msLoop` (Crochemore-Perrin 1991, Sec. 4). -/
structure MsInv (N : Nat → Nat) (l : Nat) (rev : Bool) (a b k p : Nat) : Prop where
  hk1 : 1 ≤ k
  hkp : k ≤ p
  hap : a + p ≤ b
  hbk : b + k ≤ l + 1
  hdiv : p ∣ (b - a)
  hper : IsPeriod N a (b + k - 1) p
  hleft : ∀ i < a, SuffixGt N l rev a i
  hmid : ∀ i, a < i → i < b → (i - a) % p ≠ 0 →
    ∃ t, i + t < b ∧ (∀ s < t, N (a + s) = N (i + s)) ∧ gt rev (N (a + t)) (N (i + t))

/-- Helper: when `p ∣ (b - a)` and `IsPeriod N a (b + k - 1) p`, shifting by `b - a` preserves `N`. -/
theorem period_shift_ba {N : Nat → Nat} {a b k p : Nat}
    (hdiv : p ∣ (b - a)) (hper : IsPeriod N a (b + k - 1) p)
    {j : Nat} (hj : a ≤ j) (hhi : j + (b - a) < b + k - 1) :
    N j = N (j + (b - a)) := by
  rcases hdiv with ⟨m, hm⟩
  have hmul : b - a = m * p := by rw [hm, Nat.mul_comm]
  rw [hmul]
  exact period_mul hper m j hj (by omega)

/-- Extend `IsPeriod N a (b + k - 1) p` by one character when `N (a + k - 1) = N (b + k - 1)`. -/
theorem extend_period {N : Nat → Nat} {a b k p : Nat}
    (hk1 : 1 ≤ k) (hkp : k ≤ p) (hap : a + p ≤ b) (hdiv : p ∣ (b - a))
    (hper : IsPeriod N a (b + k - 1) p)
    (heq : N (a + k - 1) = N (b + k - 1)) :
    IsPeriod N a (b + k) p := by
  intro j hlo hhi
  by_cases hlt : j + p < b + k - 1
  · exact hper j hlo hlt
  · have hlast : j + p = b + k - 1 := by omega
    have hj_eq : j = (b - p) + (k - 1) := by omega
    rcases hdiv with ⟨m, hm⟩
    have hm1 : 1 ≤ m := by
      cases m with
      | zero => simp at hm; omega
      | succ m' => omega
    have hprev : j = (a + k - 1) + (m - 1) * p := by
      have hm' : b - a = m * p := by rw [hm, Nat.mul_comm]
      have : (m - 1) * p + p = m * p := by
        cases m with
        | zero => omega
        | succ m' => simp [Nat.add_mul]
      omega
    have heq1 : N (a + k - 1) = N j := by
      rw [hprev]
      exact period_mul hper (m - 1) (a + k - 1) (by omega) (by omega)
    rw [hlast, ← heq1, heq]

/-- Helper for Branch 1 (`x = y, k = p`): `hmid` extends from `b` to `b + p`. -/
theorem hmid_branch1 {N : Nat → Nat} {a b p : Nat} {rev : Bool}
    (hp1 : 1 ≤ p) (hap : a + p ≤ b)
    (hper' : IsPeriod N a (b + p) p)
    (hmid : ∀ i, a < i → i < b → (i - a) % p ≠ 0 →
      ∃ t, i + t < b ∧ (∀ s < t, N (a + s) = N (i + s)) ∧ gt rev (N (a + t)) (N (i + t))) :
    ∀ i, a < i → i < b + p → (i - a) % p ≠ 0 →
      ∃ t, i + t < b + p ∧ (∀ s < t, N (a + s) = N (i + s)) ∧ gt rev (N (a + t)) (N (i + t)) := by
  intro i hai hib hmod
  by_cases hlt : i < b
  · rcases hmid i hai hlt hmod with ⟨t, ht, hpre, hgt⟩
    exact ⟨t, by omega, hpre, hgt⟩
  · have hi_ge : b ≤ i := by omega
    have hi'_lo : a < i - p := by
      by_cases h0 : i - p = a
      · exfalso
        have : i - a = p := by omega
        rw [this, Nat.mod_self] at hmod
        exact hmod rfl
      · omega
    have hi'_mod : (i - p - a) % p ≠ 0 := by
      have : i - a = (i - p - a) + p := by omega
      rw [this, Nat.add_mod_right] at hmod
      exact hmod
    rcases hmid (i - p) hi'_lo (by omega) hi'_mod with ⟨t, ht, hpre, hgt⟩
    refine ⟨t, by omega, fun s hs => ?_, ?_⟩
    · rw [hpre s hs]
      have hshift : i - p + s + p = i + s := by omega
      rw [← hshift]
      exact hper' (i - p + s) (by omega) (by omega)
    · have hshift : i - p + t + p = i + t := by omega
      rw [← hshift, ← hper' (i - p + t) (by omega) (by omega)]
      exact hgt

/-- Helper for Branch 3 (`gt rev x y`): `hmid` extends to `b' = b + k`, `p' = b + k - a`. -/
theorem hmid_branch3 {N : Nat → Nat} {a b k p : Nat} {rev : Bool}
    (hk1 : 1 ≤ k) (hkp : k ≤ p) (hap : a + p ≤ b) (hdiv : p ∣ (b - a))
    (hper : IsPeriod N a (b + k - 1) p)
    (hmid : ∀ i, a < i → i < b → (i - a) % p ≠ 0 →
      ∃ t, i + t < b ∧ (∀ s < t, N (a + s) = N (i + s)) ∧ gt rev (N (a + t)) (N (i + t)))
    (hgt_xy : gt rev (N (a + k - 1)) (N (b + k - 1))) :
    ∀ i, a < i → i < b + k → (i - a) % (b + k - a) ≠ 0 →
      ∃ t, i + t < b + k ∧ (∀ s < t, N (a + s) = N (i + s)) ∧ gt rev (N (a + t)) (N (i + t)) := by
  intro i hai hibk _
  by_cases hib : i < b
  · by_cases hmod : (i - a) % p ≠ 0
    · rcases hmid i hai hib hmod with ⟨t, ht, hpre, hgt⟩
      exact ⟨t, by omega, hpre, hgt⟩
    · -- i - a is a positive multiple of p, so i + (b - i + k - 1) = b + k - 1.
      have hmod0 : (i - a) % p = 0 := Classical.byContradiction hmod
      have hd_ia : p ∣ (i - a) := Nat.dvd_of_mod_eq_zero hmod0
      have hd_bi : p ∣ (b - i) := by
        have hsub : b - i = (b - a) - (i - a) := by omega
        rw [hsub]
        exact Nat.dvd_sub (by omega) hdiv hd_ia
      rcases hd_ia with ⟨m1, hm1⟩
      rcases hd_bi with ⟨m2, hm2⟩
      refine ⟨(b - i) + (k - 1), by omega, fun s hs => ?_, ?_⟩
      · have his : i + s = (a + s) + m1 * p := by
          rw [Nat.mul_comm] at hm1; omega
        rw [his]
        exact period_mul hper m1 (a + s) (by omega) (by omega)
      · have hit : i + (b - i + (k - 1)) = b + k - 1 := by omega
        have hat : a + (b - i + (k - 1)) = (a + k - 1) + m2 * p := by
          rw [Nat.mul_comm] at hm2; omega
        have h1 : m1 ≥ 1 := by
          cases m1 with
          | zero => simp at hm1; omega
          | succ _ => omega
        have hat_lt : (a + k - 1) + m2 * p < b + k - 1 := by
          have : p ≤ m1 * p := Nat.le_mul_of_pos_left p (by omega)
          rw [Nat.mul_comm] at hm1 hm2
          omega
        rw [hit, hat, ← period_mul hper m2 (a + k - 1) (by omega) hat_lt]
        exact hgt_xy
  · -- b ≤ i < b + k
    by_cases heqb : i = b
    · rw [heqb]
      refine ⟨k - 1, by omega, fun s hs => ?_, ?_⟩
      · have hshift : (a + s) + (b - a) = b + s := by omega
        rw [← hshift]
        exact period_shift_ba hdiv hper (by omega) (by omega)
      · have h1 : a + (k - 1) = a + k - 1 := by omega
        have h2 : b + (k - 1) = b + k - 1 := by omega
        rw [h1, h2]
        exact hgt_xy
    · -- b < i < b + k: shift left by (b - a) into (a, a + k) ⊆ (a, a + p) ⊆ (a, b).
      let i' := i - (b - a)
      have hi'_lo : a < i' := by omega
      have hi'_hi : i' < a + k := by omega
      have hi'_mod : (i' - a) % p ≠ 0 := by
        have : i' - a < p := by omega
        rw [Nat.mod_eq_of_lt this]
        omega
      rcases hmid i' hi'_lo (by omega) hi'_mod with ⟨t, ht, hpre, hgt⟩
      by_cases hlt : i + t < b + k - 1
      · refine ⟨t, by omega, fun s hs => ?_, ?_⟩
        · rw [hpre s hs]
          have hsh : (i' + s) + (b - a) = i + s := by omega
          rw [← hsh]
          exact period_shift_ba hdiv hper (by omega) (by omega)
        · have hsh : (i' + t) + (b - a) = i + t := by omega
          rw [← hsh, ← period_shift_ba hdiv hper (by omega) (by omega)]
          exact hgt
      · by_cases heq : i + t = b + k - 1
        · refine ⟨t, by omega, fun s hs => ?_, ?_⟩
          · rw [hpre s hs]
            have hsh : (i' + s) + (b - a) = i + s := by omega
            rw [← hsh]
            exact period_shift_ba hdiv hper (by omega) (by omega)
          · have hi't : i' + t = a + k - 1 := by omega
            rw [heq]
            rw [hi't] at hgt
            exact gt_trans hgt hgt_xy
        · -- i + t > b + k - 1: truncate at t' = (b + k - 1) - i < t.
          let t' := (b + k - 1) - i
          have ht'_lt : t' < t := by omega
          refine ⟨t', by omega, fun s hs => ?_, ?_⟩
          · rw [hpre s (by omega)]
            have hsh : (i' + s) + (b - a) = i + s := by omega
            rw [← hsh]
            exact period_shift_ba hdiv hper (by omega) (by omega)
          · have hit' : i + t' = b + k - 1 := by omega
            have hi't' : i' + t' = a + k - 1 := by omega
            rw [hit', hpre t' ht'_lt, hi't']
            exact hgt_xy

/-- Helper for Branch 4 (`gt rev y x`): `b` beats every `i < b`. -/
theorem hleft_branch4 {N : Nat → Nat} {l a b k p : Nat} {rev : Bool}
    (hk1 : 1 ≤ k) (hap : a + p ≤ b) (hbkl : b + k ≤ l) (hdiv : p ∣ (b - a))
    (hper : IsPeriod N a (b + k - 1) p)
    (hleft : ∀ i < a, SuffixGt N l rev a i)
    (hmid : ∀ i, a < i → i < b → (i - a) % p ≠ 0 →
      ∃ t, i + t < b ∧ (∀ s < t, N (a + s) = N (i + s)) ∧ gt rev (N (a + t)) (N (i + t)))
    (hgt_yx : gt rev (N (b + k - 1)) (N (a + k - 1))) :
    ∀ i < b, SuffixGt N l rev b i := by
  have hba : SuffixGt N l rev b a := by
    right
    refine ⟨k - 1, by omega, by omega, fun s hs => ?_, ?_⟩
    · have hsh : (a + s) + (b - a) = b + s := by omega
      rw [← hsh]
      exact (period_shift_ba hdiv hper (by omega) (by omega)).symm
    · have h1 : b + (k - 1) = b + k - 1 := by omega
      have h2 : a + (k - 1) = a + k - 1 := by omega
      rw [h1, h2]
      exact hgt_yx
  intro i hib
  by_cases hia : i < a
  · exact suffixGt_trans hba (hleft i hia)
  · by_cases heqa : i = a
    · subst heqa; exact hba
    · have hai : a < i := by omega
      by_cases hmod : (i - a) % p ≠ 0
      · rcases hmid i hai hib hmod with ⟨t, ht, hpre, hgt⟩
        have hai_gt : SuffixGt N l rev a i := by
          right
          exact ⟨t, by omega, by omega, hpre, hgt⟩
        exact suffixGt_trans hba hai_gt
      · -- (i - a) is a multiple of p, so N[i..i+k-1] = N[a..a+k-1] and b beats i at k - 1.
        have hmod0 : (i - a) % p = 0 := Classical.byContradiction hmod
        rcases Nat.dvd_of_mod_eq_zero hmod0 with ⟨m, hm⟩
        have hmul : i - a = m * p := by rw [hm, Nat.mul_comm]
        right
        refine ⟨k - 1, by omega, by omega, fun s hs => ?_, ?_⟩
        · have h1 : N (a + s) = N (b + s) := by
            have hsh : (a + s) + (b - a) = b + s := by omega
            rw [← hsh]
            exact period_shift_ba hdiv hper (by omega) (by omega)
          have h2 : N (a + s) = N (i + s) := by
            have hsh : i + s = (a + s) + m * p := by omega
            rw [hsh]
            exact period_mul hper m (a + s) (by omega) (by omega)
          rw [← h1, h2]
        · have hb1 : b + (k - 1) = b + k - 1 := by omega
          have hi1 : i + (k - 1) = (a + k - 1) + m * p := by omega
          have h2 : N (a + k - 1) = N (i + (k - 1)) := by
            rw [hi1]
            exact period_mul hper m (a + k - 1) (by omega) (by omega)
          rw [hb1, ← h2]
          exact hgt_yx

/-- Final specification returned by `msLoop` at loop exit. -/
structure MaximalSuffixResult (N : Nat → Nat) (l : Nat) (rev : Bool) (a p : Nat) : Prop where
  ha_lt : a < l
  hp_pos : 1 ≤ p
  hap_le : a + p ≤ l
  hper : IsPeriod N a l p
  hmax : ∀ i < l, i ≠ a → SuffixGt N l rev a i
  hmin_wit : ∀ d, 1 ≤ d → d < p →
    ∃ t, a + d + t < l ∧ (∀ s < t, N (a + s) = N (a + d + s)) ∧ gt rev (N (a + t)) (N (a + d + t))

/-- Extract `MaximalSuffixResult` from `MsInv` when the loop terminates (`¬ (b + k ≤ l)`). -/
theorem msInv_finish {N : Nat → Nat} {l a b k p : Nat} {rev : Bool}
    (hl : 1 ≤ l) (inv : MsInv N l rev a b k p) (hstop : ¬ (b + k ≤ l)) :
    MaximalSuffixResult N l rev a p := by
  have hk1 := inv.hk1
  have hkp := inv.hkp
  have hap := inv.hap
  have hbk := inv.hbk
  have hbkl : b + k - 1 = l := by omega
  have hper_l : IsPeriod N a l p := by
    rw [← hbkl]; exact inv.hper
  have hap_le : a + p ≤ l := by omega
  have hmax : ∀ i < l, i ≠ a → SuffixGt N l rev a i := by
    intro i hil hne
    by_cases hia : i < a
    · exact inv.hleft i hia
    · have hai : a < i := by omega
      by_cases hib : i < b
      · by_cases hmod : (i - a) % p ≠ 0
        · rcases inv.hmid i hai hib hmod with ⟨t, ht, hpre, hgt⟩
          right
          exact ⟨t, by omega, by omega, hpre, hgt⟩
        · have hmod0 : (i - a) % p = 0 := Classical.byContradiction hmod
          rcases Nat.dvd_of_mod_eq_zero hmod0 with ⟨m, hm⟩
          have hmul : i - a = m * p := by rw [hm, Nat.mul_comm]
          left
          refine ⟨fun s _ his => ?_, hai⟩
          have hsh : i + s = (a + s) + m * p := by omega
          rw [hsh]
          exact period_mul hper_l m (a + s) (by omega) (by omega)
      · -- b ≤ i < l
        by_cases heqb : i = b
        · rw [heqb]
          left
          refine ⟨fun s _ hbs => ?_, by omega⟩
          have hsh : (a + s) + (b - a) = b + s := by omega
          rw [← hsh]
          exact period_shift_ba inv.hdiv inv.hper (by omega) (by omega)
        · -- b < i < l: map left by b - a into (a, a + p).
          let i' := i - (b - a)
          have hi'_lo : a < i' := by omega
          have hi'_hi : i' < a + k - 1 := by omega
          have hi'_mod : (i' - a) % p ≠ 0 := by
            have : i' - a < p := by omega
            rw [Nat.mod_eq_of_lt this]
            omega
          rcases inv.hmid i' hi'_lo (by omega) hi'_mod with ⟨t, ht, hpre, hgt⟩
          by_cases hitl : i + t < l
          · right
            refine ⟨t, by omega, hitl, fun s hs => ?_, ?_⟩
            · rw [hpre s hs]
              have hsh : (i' + s) + (b - a) = i + s := by omega
              rw [← hsh]
              exact period_shift_ba inv.hdiv inv.hper (by omega) (by omega)
            · have hsh : (i' + t) + (b - a) = i + t := by omega
              rw [← hsh, ← period_shift_ba inv.hdiv inv.hper (by omega) (by omega)]
              exact hgt
          · left
            refine ⟨fun s _ his => ?_, hai⟩
            have hst : s < t := by omega
            rw [hpre s hst]
            have hsh : (i' + s) + (b - a) = i + s := by omega
            rw [← hsh]
            exact period_shift_ba inv.hdiv inv.hper (by omega) (by omega)
  have hmin_wit : ∀ d, 1 ≤ d → d < p →
      ∃ t, a + d + t < l ∧ (∀ s < t, N (a + s) = N (a + d + s)) ∧ gt rev (N (a + t)) (N (a + d + t)) := by
    intro d hd1 hdp
    have hmod : (a + d - a) % p ≠ 0 := by
      have : a + d - a = d := by omega
      rw [this, Nat.mod_eq_of_lt hdp]
      omega
    rcases inv.hmid (a + d) (by omega) (by omega) hmod with ⟨t, ht, hpre, hgt⟩
    exact ⟨t, by omega, hpre, hgt⟩
  exact ⟨by omega, by omega, hap_le, hper_l, hmax, hmin_wit⟩

/-- Main inductive proof that `msLoop` satisfies `MaximalSuffixResult`. -/
theorem msLoop_spec (N : Nat → Nat) (l : Nat) (rev : Bool) (hl : 1 ≤ l)
    (a b k p : Nat) (hinv : 1 ≤ k ∧ k ≤ p ∧ a + p ≤ b) (inv : MsInv N l rev a b k p) :
    let res := msLoop N l rev a b k p hinv
    MaximalSuffixResult N l rev res.1 res.2 := by
  unfold msLoop
  split
  · rename_i hbkl
    dsimp only
    split
    · rename_i heq
      have hper' : IsPeriod N a (b + k) p :=
        extend_period inv.hk1 inv.hkp inv.hap inv.hdiv inv.hper heq
      split
      · rename_i hkp
        subst hkp
        have hdiv' : k ∣ (b + k - a) := by
          have : b + k - a = (b - a) + k := by omega
          rw [this]
          exact Nat.dvd_add inv.hdiv (Nat.dvd_refl k)
        have inv' : MsInv N l rev a (b + k) 1 k := {
          hk1 := by omega
          hkp := by omega
          hap := by omega
          hbk := by omega
          hdiv := hdiv'
          hper := by simpa using hper'
          hleft := inv.hleft
          hmid := hmid_branch1 (by omega) inv.hap hper' inv.hmid
        }
        exact msLoop_spec N l rev hl a (b + k) 1 k (by omega) inv'
      · rename_i hkp
        have inv' : MsInv N l rev a b (k + 1) p := {
          hk1 := by omega
          hkp := by omega
          hap := inv.hap
          hbk := by omega
          hdiv := inv.hdiv
          hper := by simpa using hper'
          hleft := inv.hleft
          hmid := inv.hmid
        }
        exact msLoop_spec N l rev hl a b (k + 1) p (by omega) inv'
    · rename_i hne
      split
      · rename_i hcond
        have hgt_xy : gt rev (N (a + k - 1)) (N (b + k - 1)) := by
          cases rev <;> simp [gt] at hcond ⊢ <;> exact hcond
        have inv' : MsInv N l rev a (b + k) 1 (b + k - a) := {
          hk1 := by omega
          hkp := by omega
          hap := by omega
          hbk := by omega
          hdiv := Nat.dvd_refl (b + k - a)
          hper := fun j hlo hhi => by omega
          hleft := inv.hleft
          hmid := hmid_branch3 inv.hk1 inv.hkp inv.hap inv.hdiv inv.hper inv.hmid hgt_xy
        }
        exact msLoop_spec N l rev hl a (b + k) 1 (b + k - a) (by omega) inv'
      · rename_i hcond
        have hgt_yx : gt rev (N (b + k - 1)) (N (a + k - 1)) := by
          cases rev <;> simp [gt] at hcond ⊢ <;> omega
        have inv' : MsInv N l rev b (b + 1) 1 1 := {
          hk1 := by omega
          hkp := by omega
          hap := by omega
          hbk := by omega
          hdiv := by simp
          hper := fun j hlo hhi => by omega
          hleft := hleft_branch4 inv.hk1 inv.hap hbkl inv.hdiv inv.hper inv.hleft inv.hmid hgt_yx
          hmid := fun i hi1 hi2 _ => by omega
        }
        exact msLoop_spec N l rev hl b (b + 1) 1 1 (by omega) inv'
  · rename_i hstop
    exact msInv_finish hl inv hstop
termination_by 2 * l + 1 - (a + b + k)
decreasing_by all_goals omega

/-- `maximalSuffix N l rev` satisfies the full Crochemore-Perrin maximal-suffix specification. -/
theorem maximalSuffix_spec (N : Nat → Nat) (l : Nat) (rev : Bool) (hl : 1 ≤ l) :
    let res := maximalSuffix N l rev
    MaximalSuffixResult N l rev res.1 res.2 := by
  apply msLoop_spec N l rev hl 0 1 1 1 (by omega)
  exact {
    hk1 := by omega
    hkp := by omega
    hap := by omega
    hbk := by omega
    hdiv := by simp
    hper := fun j hlo hhi => by omega
    hleft := fun i hi => by omega
    hmid := fun i hi1 hi2 _ => by omega
  }

/-- Critical factorization chosen by `two_way` in `strstr.sk:96-103`. -/
def criticalFactor (N : Nat → Nat) (l : Nat) : Nat × Nat :=
  let (ms1, p1) := maximalSuffix N l false
  let (ms2, p2) := maximalSuffix N l true
  if ms2 > ms1 then (ms2, p2) else (ms1, p1)

/-- Helper exposing the winning order `rev0` and its dual `ms' ≤ ms`. -/
theorem criticalFactor_orders (N : Nat → Nat) (l : Nat) (hl : 1 ≤ l) :
    let (ms, p) := criticalFactor N l
    ∃ rev0 ms' p',
      MaximalSuffixResult N l rev0 ms p ∧
      MaximalSuffixResult N l (!rev0) ms' p' ∧
      ms' ≤ ms := by
  unfold criticalFactor
  have h1 := maximalSuffix_spec N l false hl
  have h2 := maximalSuffix_spec N l true hl
  dsimp only
  split
  · rename_i hgt
    exact ⟨true, (maximalSuffix N l false).1, (maximalSuffix N l false).2, h2, h1, by omega⟩
  · rename_i hle
    exact ⟨false, (maximalSuffix N l true).1, (maximalSuffix N l true).2, h1, h2, by omega⟩

/-- **Theorem 1 (`cft_right`)**: exact match to `TwoWay._cft_right_axiom` (`dev/proof/search.py:770-781`).
    For `(ms, p) = criticalFactor N l`, any `ms ≤ k < l` and `1 ≤ d ≤ k - ms`:
      either `N (k - d) = N k`,
      or `∃ tc, max ms d ≤ tc ∧ tc < k ∧ N (tc - d) ≠ N tc`. -/
theorem cft_right (N : Nat → Nat) (l : Nat) (hl : 1 ≤ l) :
    let (ms, _) := criticalFactor N l
    ∀ k d, ms ≤ k → k < l → 1 ≤ d → d ≤ k - ms →
      N (k - d) = N k ∨ ∃ tc, max ms d ≤ tc ∧ tc < k ∧ N (tc - d) ≠ N tc := by
  have hord := criticalFactor_orders N l hl
  rcases hcf : criticalFactor N l with ⟨ms, p⟩
  rw [hcf] at hord
  dsimp only at hord ⊢
  rcases hord with ⟨rev0, ms', p', hR, hR', hms'⟩
  have hms_lt := hR.ha_lt
  have hms'_lt := hR'.ha_lt
  intro k d hmsk hkl hd1 hdk
  by_cases heq : N (k - d) = N k
  · exact Or.inl heq
  · right
    apply Classical.byContradiction
    intro hno
    have hall : ∀ tc, max ms d ≤ tc → tc < k → N (tc - d) = N tc := by
      intro tc h1 h2
      exact Classical.byContradiction fun hne => hno ⟨tc, h1, h2, hne⟩
    rcases gt_trichotomy rev0 heq with hgt1 | hgt2
    · -- Case 2 / 3: gt rev0 (N (k - d)) (N k)
      by_cases hdm : d ≤ ms
      · -- Case 2: d ≤ ms -> suffix(ms - d) beats suffix(ms) under rev0.
        have hbeat : SuffixGt N l rev0 (ms - d) ms := by
          right
          refine ⟨k - ms, by omega, by omega, fun s hs => ?_, ?_⟩
          · have htc := hall (ms + s) (by omega) (by omega)
            have h1 : ms + s - d = ms - d + s := by omega
            rw [h1] at htc
            exact htc
          · have h1 : ms - d + (k - ms) = k - d := by omega
            have h2 : ms + (k - ms) = k := by omega
            rw [h1, h2]
            exact hgt1
        exact suffixGt_asym (hR.hmax (ms - d) (by omega) (by omega)) hbeat
      · -- Case 3: d > ms ≥ ms' -> suffix(ms' + d) beats suffix(ms') under !rev0.
        have hbeat : SuffixGt N l (!rev0) (ms' + d) ms' := by
          right
          refine ⟨k - (ms' + d), by omega, by omega, fun s hs => ?_, ?_⟩
          · have htc := hall (ms' + d + s) (by omega) (by omega)
            have h1 : ms' + d + s - d = ms' + s := by omega
            rw [h1] at htc
            exact htc.symm
          · have h1 : ms' + d + (k - (ms' + d)) = k := by omega
            have h2 : ms' + (k - (ms' + d)) = k - d := by omega
            rw [h1, h2]
            exact gt_flip.mpr hgt1
        exact suffixGt_asym (hR'.hmax (ms' + d) (by omega) (by omega)) hbeat
    · -- Case 1: gt rev0 (N k) (N (k - d)) -> suffix(ms + d) beats suffix(ms) under rev0.
      have hbeat : SuffixGt N l rev0 (ms + d) ms := by
        right
        refine ⟨k - (ms + d), by omega, by omega, fun s hs => ?_, ?_⟩
        · have htc := hall (ms + d + s) (by omega) (by omega)
          have h1 : ms + d + s - d = ms + s := by omega
          rw [h1] at htc
          exact htc.symm
        · have h1 : ms + d + (k - (ms + d)) = k := by omega
          have h2 : ms + (k - (ms + d)) = k - d := by omega
          rw [h1, h2]
          exact hgt2
      exact suffixGt_asym (hR.hmax (ms + d) (by omega) (by omega)) hbeat

/-- **Theorem 2 (`cft_periodic_ms_le_p`)**: exact match to `dev/proof/search.py:657` (`per.pc.append(S.ule(ms, p_orig))`).
    If `N[0..ms) = N[p..p+ms)`, then `ms < p` (hence `ms ≤ p`). -/
theorem cft_periodic_ms_le_p (N : Nat → Nat) (l : Nat) (hl : 1 ≤ l) :
    let (ms, p) := criticalFactor N l
    (∀ i < ms, N i = N (i + p)) → ms ≤ p := by
  have hord := criticalFactor_orders N l hl
  rcases hcf : criticalFactor N l with ⟨ms, p⟩
  rw [hcf] at hord
  dsimp only at hord ⊢
  rcases hord with ⟨rev0, ms', p', hR, _, _⟩
  have hms_lt := hR.ha_lt
  have hp_pos := hR.hp_pos
  intro hper_pre
  have hper_all : IsPeriod N 0 l p := by
    intro j _ hjp
    by_cases hjm : j < ms
    · exact hper_pre j hjm
    · exact hR.hper j (by omega) hjp
  by_cases hle : ms ≤ p
  · exact hle
  · exfalso
    have hbeat : SuffixGt N l rev0 (ms - p) ms := by
      left
      refine ⟨fun s _ hms => ?_, by omega⟩
      have h1 : (ms - p + s) + p = ms + s := by omega
      rw [← h1]
      exact hper_all (ms - p + s) (by omega) (by omega)
    exact suffixGt_asym (hR.hmax (ms - p) (by omega) (by omega)) hbeat

/-- Key lemma for the non-periodic left-half shift: any global period `d` of `N[0..l)`
    with `ms < d ≤ l - ms` must be divisible by `p` (and hence makes `N` periodic with `p`). -/
theorem global_period_dvd_p {N : Nat → Nat} {l ms p ms' p' : Nat} {rev0 : Bool}
    (hR : MaximalSuffixResult N l rev0 ms p)
    (hR' : MaximalSuffixResult N l (!rev0) ms' p')
    (hms' : ms' ≤ ms)
    {d : Nat} (hd_gt : ms < d) (hd_le : d ≤ l - ms)
    (hd_per : IsPeriod N 0 l d) :
    p ∣ d := by
  have hp_pos := hR.hp_pos
  have hp_le_d : p ≤ d := by
    apply Classical.byContradiction
    intro hlt
    rcases hR.hmin_wit d (by omega) (by omega) with ⟨t, ht, _, hgt⟩
    have heq := hd_per (ms + t) (by omega) (by omega)
    have h1 : ms + t + d = ms + d + t := by omega
    rw [h1] at heq
    rw [heq] at hgt
    exact gt_irrefl rev0 _ hgt
  have hdm := Nat.div_add_mod d p
  rw [Nat.mul_comm] at hdm
  have hr_lt : d % p < p := Nat.mod_lt d (by omega)
  generalize hq_eq : d / p = q at hdm
  generalize hr_eq : d % p = r at hdm hr_lt
  have hqr : d = q * p + r := by omega
  have hq_pos : 1 ≤ q := by
    cases q with
    | zero => simp at hqr; omega
    | succ _ => omega
  by_cases hr0 : r = 0
  · exact ⟨q, by rw [Nat.mul_comm]; omega⟩
  · exfalso
    rcases hR.hmin_wit r (by omega) hr_lt with ⟨t, ht, hpre, hgt⟩
    by_cases hrm : r ≤ ms
    · -- Case 1: r ≤ ms -> suffix(ms - r) beats suffix(ms) under rev0 at u = r + t!
      have hbeat : SuffixGt N l rev0 (ms - r) ms := by
        right
        refine ⟨r + t, by omega, by omega, fun s hs => ?_, ?_⟩
        · by_cases hsr : s < r
          · have h1 : N (ms - r + s) = N (ms - r + s + d) :=
              hd_per (ms - r + s) (by omega) (by omega)
            have h2 : ms - r + s + d = (ms + s) + q * p := by omega
            rw [h1, h2]
            exact (period_mul hR.hper q (ms + s) (by omega) (by omega)).symm
          · have h1 : ms - r + s = ms + (s - r) := by omega
            have h2 : ms + s = ms + r + (s - r) := by omega
            rw [h1, h2]
            exact hpre (s - r) (by omega)
        · have h1 : ms - r + (r + t) = ms + t := by omega
          have h2 : ms + (r + t) = ms + r + t := by omega
          rw [h1, h2]
          exact hgt
      exact suffixGt_asym (hR.hmax (ms - r) (by omega) (by omega)) hbeat
    · -- Case 2: r > ms ≥ ms' -> suffix(ms' + r) beats suffix(ms') under !rev0 at u = (ms - ms') + t!
      have hbeat : SuffixGt N l (!rev0) (ms' + r) ms' := by
        right
        refine ⟨(ms - ms') + t, by omega, by omega, fun s hs => ?_, ?_⟩
        · by_cases hsm : s < ms - ms'
          · have h1 : N (ms' + s) = N (ms' + s + d) :=
              hd_per (ms' + s) (by omega) (by omega)
            have h2 : ms' + s + d = (ms' + r + s) + q * p := by omega
            rw [h1, h2]
            exact period_mul hR.hper q (ms' + r + s) (by omega) (by omega)
          · have h1 : ms' + r + s = ms + r + (s - (ms - ms')) := by omega
            have h2 : ms' + s = ms + (s - (ms - ms')) := by omega
            rw [h1, h2]
            exact (hpre (s - (ms - ms')) (by omega)).symm
        · have h1 : ms' + r + ((ms - ms') + t) = ms + r + t := by omega
          have h2 : ms' + ((ms - ms') + t) = ms + t := by omega
          rw [h1, h2]
          exact gt_flip.mpr hgt
      exact suffixGt_asym (hR'.hmax (ms' + r) (by omega) (by omega)) hbeat

/-- **Theorem 3 (`cft_left`)**: exact match to `TwoWay._cft_left_axiom` (`dev/proof/search.py:783-797`).
    For `(ms, p) = criticalFactor N l`:
      - If periodic (`∀ i < ms, N i = N (i + p)`): for any `1 ≤ d < p`,
        `∃ tc, max ms d ≤ tc ∧ tc < l ∧ N (tc - d) ≠ N tc`.
      - If non-periodic (`∃ i < ms, N i ≠ N (i + p)`): let `hi = if l - ms < ms then ms else l - ms + 1`;
        for any `1 ≤ d < hi`, `∃ tc, max ms d ≤ tc ∧ tc < l ∧ N (tc - d) ≠ N tc`. -/
theorem cft_left (N : Nat → Nat) (l : Nat) (hl : 1 ≤ l) :
    let (ms, p) := criticalFactor N l
    let periodic := ∀ i < ms, N i = N (i + p)
    let hi := if periodic then p else (if l - ms < ms then ms else l - ms + 1)
    ∀ d, 1 ≤ d → d < hi →
      ∃ tc, max ms d ≤ tc ∧ tc < l ∧ N (tc - d) ≠ N tc := by
  have hord := criticalFactor_orders N l hl
  rcases hcf : criticalFactor N l with ⟨ms, p⟩
  rw [hcf] at hord
  dsimp only at hord ⊢
  rcases hord with ⟨rev0, ms', p', hR, hR', hms'⟩
  have hms_lt := hR.ha_lt
  have hp_pos := hR.hp_pos
  have hap_le := hR.hap_le
  intro d hd1 hdhi
  apply Classical.byContradiction
  intro hno
  have hall : ∀ tc, max ms d ≤ tc → tc < l → N (tc - d) = N tc := by
    intro tc h1 h2
    exact Classical.byContradiction fun hne => hno ⟨tc, h1, h2, hne⟩
  -- Case A: d < p contradicts minimal period of N[ms..l).
  by_cases hdp : d < p
  · rcases hR.hmin_wit d hd1 hdp with ⟨t, ht, _, hgt⟩
    have htc := hall (ms + d + t) (by omega) ht
    have h1 : ms + d + t - d = ms + t := by omega
    rw [h1] at htc
    rw [htc] at hgt
    exact gt_irrefl rev0 _ hgt
  · -- So p ≤ d; hence periodic cannot hold (since then d < p).
    have hnot_per : ¬ (∀ i < ms, N i = N (i + p)) := by
      intro hper
      rw [if_pos hper] at hdhi
      omega
    rw [if_neg hnot_per] at hdhi
    -- Case B1: d ≤ ms -> suffix(ms - d) properly extends suffix(ms).
    by_cases hdm : d ≤ ms
    · have hbeat : SuffixGt N l rev0 (ms - d) ms := by
        left
        refine ⟨fun s _ hms => ?_, by omega⟩
        have htc := hall (ms + s) (by omega) hms
        have h1 : ms + s - d = ms - d + s := by omega
        rw [h1] at htc
        exact htc
      exact suffixGt_asym (hR.hmax (ms - d) (by omega) (by omega)) hbeat
    · -- Case B2: ms < d < hi -> ms ≤ l - ms and d ≤ l - ms, and d is a global period of N[0..l).
      have hd_le : d ≤ l - ms := by
        by_cases hcmp : l - ms < ms
        · simp only [hcmp, ↓reduceIte] at hdhi; omega
        · simp only [hcmp, ↓reduceIte] at hdhi; omega
      have hd_per : IsPeriod N 0 l d := by
        intro j _ hjd
        have htc := hall (j + d) (by omega) hjd
        have h1 : j + d - d = j := by omega
        rw [h1] at htc
        exact htc
      -- By global_period_dvd_p, d = q * p with q ≥ 1.
      rcases global_period_dvd_p hR hR' hms' (by omega) hd_le hd_per with ⟨q, hqd⟩
      have hq1 : 1 ≤ q := by
        cases q with
        | zero => simp at hqd; omega
        | succ _ => omega
      -- Deduce N is periodic with period p, contradicting hnot_per!
      apply hnot_per
      intro i him
      have h1 : N i = N (i + d) := hd_per i (by omega) (by omega)
      by_cases hip : i + p < ms
      · have h2 : N (i + p) = N (i + p + d) := hd_per (i + p) (by omega) (by omega)
        have h3 : N (i + d) = N (i + d + p) := hR.hper (i + d) (by omega) (by omega)
        have h4 : i + p + d = i + d + p := by omega
        rw [h1, h3, ← h4, ← h2]
      · have h2 : i + d = (i + p) + (q - 1) * p := by
          have : (q - 1) * p + p = p * q := by
            cases q with
            | zero => omega
            | succ q' => simp [Nat.mul_succ, Nat.mul_comm]
          omega
        rw [h1, h2]
        exact (period_mul hR.hper (q - 1) (i + p) (by omega) (by omega)).symm

/-- Byte-alphabet (`UInt8`) wrapper matching `strstr.sk`'s `n : *u8` directly. -/
theorem cft_u8_complete (N : Nat → UInt8) (l : Nat) (hl : 1 ≤ l) :
    let Nf := fun i => (N i).toNat
    let (ms, p) := criticalFactor Nf l
    let periodic := ∀ i < ms, N i = N (i + p)
    let hi := if periodic then p else (if l - ms < ms then ms else l - ms + 1)
    (ms < l ∧ 1 ≤ p ∧ ms + p ≤ l)
    ∧ (periodic → ms ≤ p)
    ∧ (∀ k d, ms ≤ k → k < l → 1 ≤ d → d ≤ k - ms →
        N (k - d) = N k ∨ ∃ tc, max ms d ≤ tc ∧ tc < k ∧ N (tc - d) ≠ N tc)
    ∧ (∀ d, 1 ≤ d → d < hi →
        ∃ tc, max ms d ≤ tc ∧ tc < l ∧ N (tc - d) ≠ N tc) := by
  intro Nf
  have heq_iff : ∀ a b : Nat, Nf a = Nf b ↔ N a = N b := by
    intro a b
    constructor
    · intro h; exact UInt8.eq_of_toBitVec_eq (BitVec.eq_of_toNat_eq h)
    · intro h; simp [Nf, h]
  have hper_iff :
      (∀ i < (criticalFactor Nf l).1, Nf i = Nf (i + (criticalFactor Nf l).2)) ↔
      (∀ i < (criticalFactor Nf l).1, N i = N (i + (criticalFactor Nf l).2)) := by
    constructor
    · intro h i hi; exact (heq_iff _ _).mp (h i hi)
    · intro h i hi; exact (heq_iff _ _).mpr (h i hi)
  have hord := criticalFactor_orders Nf l hl
  rcases hord with ⟨_, _, _, hR, _, _⟩
  refine ⟨⟨hR.ha_lt, hR.hp_pos, hR.hap_le⟩, ?_, ?_, ?_⟩
  · intro hper
    exact cft_periodic_ms_le_p Nf l hl (hper_iff.mpr hper)
  · intro k d h1 h2 h3 h4
    rcases cft_right Nf l hl k d h1 h2 h3 h4 with heq | ⟨tc, htc1, htc2, hne⟩
    · exact Or.inl ((heq_iff _ _).mp heq)
    · exact Or.inr ⟨tc, htc1, htc2, fun h => hne ((heq_iff _ _).mpr h)⟩
  · intro d hd1 hdhi
    have hdhi' : d < (if (∀ i < (criticalFactor Nf l).1, Nf i = Nf (i + (criticalFactor Nf l).2))
                      then (criticalFactor Nf l).2
                      else (if l - (criticalFactor Nf l).1 < (criticalFactor Nf l).1
                            then (criticalFactor Nf l).1
                            else l - (criticalFactor Nf l).1 + 1)) := by
      simpa [hper_iff] using hdhi
    rcases cft_left Nf l hl d hd1 hdhi' with ⟨tc, htc1, htc2, hne⟩
    exact ⟨tc, htc1, htc2, fun h => hne ((heq_iff _ _).mpr h)⟩

end StrCFT

#print axioms StrCFT.maximalSuffix_spec
#print axioms StrCFT.cft_right
#print axioms StrCFT.cft_periodic_ms_le_p
#print axioms StrCFT.cft_left
#print axioms StrCFT.cft_u8_complete
