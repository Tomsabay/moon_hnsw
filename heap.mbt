///|
/// Candidate node paired with distance for HNSW beam search heaps.
priv struct Candidate {
  node : Int32
  dist : Double
}

///|
/// Binary min-heap keyed by smallest `dist` (tie-broken by smaller `node`).
priv struct MinHeap {
  items : Array[Candidate]
}

///|
fn MinHeap::new(capacity~ : Int32 = 32) -> MinHeap {
  { items: Array(capacity~), }
}

///|
fn MinHeap::is_empty(self : MinHeap) -> Bool {
  self.items.is_empty()
}

///|
fn cand_less(a : Candidate, b : Candidate) -> Bool {
  a.dist < b.dist || (a.dist == b.dist && a.node < b.node)
}

///|
fn MinHeap::push(self : MinHeap, c : Candidate) -> Unit {
  self.items.push(c)
  let mut i = self.items.length() - 1
  while i > 0 {
    let p = (i - 1) >> 1
    if cand_less(self.items[i], self.items[p]) {
      let tmp = self.items[i]
      self.items[i] = self.items[p]
      self.items[p] = tmp
      i = p
    } else {
      break
    }
  }
}

///|
fn MinHeap::pop(self : MinHeap) -> Candidate? {
  let n = self.items.length()
  if n == 0 {
    return None
  }
  let top = self.items[0]
  let last = self.items.pop()
  if n > 1 {
    match last {
      Some(v) => self.items[0] = v
      None => ()
    }
    let m = self.items.length()
    let mut i = 0
    while true {
      let left = i * 2 + 1
      let right = left + 1
      let mut smallest = i
      if left < m && cand_less(self.items[left], self.items[smallest]) {
        smallest = left
      }
      if right < m && cand_less(self.items[right], self.items[smallest]) {
        smallest = right
      }
      if smallest == i {
        break
      }
      let tmp = self.items[i]
      self.items[i] = self.items[smallest]
      self.items[smallest] = tmp
      i = smallest
    }
  }
  Some(top)
}

///|
/// Binary max-heap keyed by largest `dist` (used for keeping the closest `ef` window).
priv struct MaxHeap {
  items : Array[Candidate]
}

///|
fn MaxHeap::new(capacity~ : Int32 = 32) -> MaxHeap {
  { items: Array(capacity~), }
}

///|
fn MaxHeap::length(self : MaxHeap) -> Int32 {
  self.items.length()
}

///|
fn MaxHeap::peek(self : MaxHeap) -> Candidate? {
  if self.items.is_empty() {
    None
  } else {
    Some(self.items[0])
  }
}

///|
fn cand_greater(a : Candidate, b : Candidate) -> Bool {
  a.dist > b.dist || (a.dist == b.dist && a.node > b.node)
}

///|
fn MaxHeap::push(self : MaxHeap, c : Candidate) -> Unit {
  self.items.push(c)
  let mut i = self.items.length() - 1
  while i > 0 {
    let p = (i - 1) >> 1
    if cand_greater(self.items[i], self.items[p]) {
      let tmp = self.items[i]
      self.items[i] = self.items[p]
      self.items[p] = tmp
      i = p
    } else {
      break
    }
  }
}

///|
fn MaxHeap::pop(self : MaxHeap) -> Candidate? {
  let n = self.items.length()
  if n == 0 {
    return None
  }
  let top = self.items[0]
  let last = self.items.pop()
  if n > 1 {
    match last {
      Some(v) => self.items[0] = v
      None => ()
    }
    let m = self.items.length()
    let mut i = 0
    while true {
      let left = i * 2 + 1
      let right = left + 1
      let mut largest = i
      if left < m && cand_greater(self.items[left], self.items[largest]) {
        largest = left
      }
      if right < m && cand_greater(self.items[right], self.items[largest]) {
        largest = right
      }
      if largest == i {
        break
      }
      let tmp = self.items[i]
      self.items[i] = self.items[largest]
      self.items[largest] = tmp
      i = largest
    }
  }
  Some(top)
}

///|
/// Return all items sorted ascending by `(dist, node)`.
fn MaxHeap::into_sorted_asc(self : MaxHeap) -> Array[Candidate] {
  let arr = self.items.copy()
  arr.sort_by(fn(a, b) {
    if a.dist < b.dist {
      -1
    } else if a.dist > b.dist {
      1
    } else {
      a.node.compare(b.node)
    }
  })
  arr
}
