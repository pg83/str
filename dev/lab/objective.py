import collections

import fleet

GRID_FROM = 9


def setting_value(v):
    return str(fleet.NEVER) if v in ('never', 'SIZE_MAX') else str(v)


def large(slot):
    family, _, k = slot.partition('.')
    return bool(k) and int(k) >= GRID_FROM


class Tournament:

    def __init__(self, units, able, wins, order, paths):
        self.wins = collections.defaultdict(list)
        self.order, self.paths = {}, collections.defaultdict(list)
        for u in units:
            for slot, winner in getattr(u, wins).items():
                if slot in fleet.SETTINGS or winner.split('+')[0] in able.get(slot, ()):
                    self.wins[slot].append(winner)
                    self.order.setdefault(slot, getattr(u, order).get(slot, []))
            for row in getattr(u, paths):
                self.paths[row[0]].append((u.name,) + tuple(row[1:]))
        self.cands = {slot: self.order[slot] for slot in self.wins}

    def choose(self):
        picks, settings = {}, {}
        for slot, winners in self.wins.items():
            count = collections.Counter(winners)
            top = max(count.values())
            order = self.order[slot]
            picks[slot] = min((w for w in count if count[w] == top), key=lambda w: order.index(w) if w in order else len(order))
        for setting, family in fleet.PLACED.items():
            values = collections.Counter(int(c.split('=')[-1]) for s, c in picks.items() if s.split('.')[0] == family and '+%s=' % setting in c)
            if values:
                top = max(values.values())
                settings[setting] = min(v for v in values if values[v] == top)
        return picks, settings
