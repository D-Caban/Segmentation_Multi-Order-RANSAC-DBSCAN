// VoxelMind spatial tools (imperial): deterministic geometry queries over the scene graph.
// Scene graph values are feet / square feet; z is height above the floor.
// The language model never measures: it calls these and explains the results.
function makeTools(S) {
  const b64 = s => Uint8Array.from(atob(s), c => c.charCodeAt(0));
  const FT = 3.280839895;
  const G = S.floor_grid, nx = G.nx, ny = G.ny, cell = G.cell;
  const bits = b64(G.occupied_bits), topDm = b64(G.top_height_dm);
  const ox = S.meta.grid_origin[0], oy = S.meta.grid_origin[1];
  const occ = (i, j) => (bits[(j * nx + i) >> 3] >> (7 - ((j * nx + i) & 7))) & 1;
  const byId = Object.fromEntries(S.objects.map(o => [o.id, o]));
  const r1 = x => Math.round(x * 10) / 10;
  const slim = o => ({ id: o.id, class: o.class, confidence: o.confidence, centroid_ft: o.centroid, dims_ft: o.dims,
    ...(o.rack ? { utilization: o.rack.utilization, slots_occupied: o.rack.slots_occupied, slots_total: o.rack.slots_total } : {}),
    ...(o.mep ? { system: o.mep.system, size: o.mep.size, length_ft: o.mep.length_ft, bottom_elev_ft: o.mep.bottom_elev_ft } : {}) });
  // underside of the lowest overhead MEP per floor cell, cm above the floor (65535 = none)
  const ovCm = G.overhead_bottom_cm ? new Uint16Array(b64(G.overhead_bottom_cm).buffer) : null;
  const sysById = Object.fromEntries((S.systems || []).map(s => [s.id, s]));
  const sysView = (s, full) => ({ id: s.id, type: s.type, label: s.label, confidence: s.confidence, counts: s.counts,
    length_ft: s.length_ft, lengths_by_size: s.lengths_by_size, lowest_elev_ft: s.lowest_elev_ft,
    ...(full ? { elements: s.elements.filter(e => byId[e] && byId[e].class !== 'hanger').map(e => slim(byId[e])),
      hangers: s.elements.filter(e => byId[e] && byId[e].class === 'hanger').length } : {}) });
  const gap = (a, b) => { let s = 0; for (let k = 0; k < 3; k++) { const d = Math.max(0, a.bbox_min[k] - b.bbox_max[k], b.bbox_min[k] - a.bbox_max[k]); s += d * d; } return Math.sqrt(s); };
  const T = {
    get_scene_summary: () => ({ name: S.meta.name, units: 'feet, square feet; z = height above floor', envelope: S.envelope, counts: S.counts,
      racks: S.objects.filter(o => o.rack).map(slim), aisles: S.aisles.length, doors: S.doors.length,
      free_floor_ft2: G.free_area_ft2,
      mep_systems: (S.systems || []).map(s => ({ id: s.id, type: s.type, elements: s.elements.length })),
      total_slots: S.objects.reduce((a, o) => a + (o.rack ? o.rack.slots_total : 0), 0),
      occupied_slots: S.objects.reduce((a, o) => a + (o.rack ? o.rack.slots_occupied : 0), 0) }),
    list_objects: ({ class: c } = {}) => ({ objects: S.objects.filter(o => !c || o.class === c).map(slim) }),
    get_object: ({ id }) => { const o = byId[String(id).toUpperCase()]; if (!o) return { error: 'unknown id ' + id };
      const { rack, ...rest } = o; return rack ? { ...rest, rack: { ...rack, slots: undefined } } : rest; },
    rack_utilization: ({ id, level } = {}) => ({ racks: S.objects.filter(o => o.rack && (!id || o.id === String(id).toUpperCase())).map(o => {
      const sl = o.rack.slots.filter(s => !level || s.level === +level);
      const lv = {}; o.rack.slots.forEach(s => { lv[s.level] = lv[s.level] || [0, 0]; lv[s.level][1]++; if (s.occupied) lv[s.level][0]++; });
      return { id: o.id, bays: o.rack.bays, levels: o.rack.levels, sides: o.rack.sides, bay_width_ft: o.rack.bay_width,
        beam_heights_ft: o.rack.beam_heights, occupied: sl.filter(s => s.occupied).length, total: sl.length,
        utilization: Math.round(100 * sl.filter(s => s.occupied).length / Math.max(sl.length, 1)) / 100,
        by_level: Object.fromEntries(Object.entries(lv).map(([k, v]) => [k, `${v[0]}/${v[1]}`])) }; }) }),
    find_empty_slots: ({ rack_id, level, limit = 20 } = {}) => {
      const out = []; S.objects.filter(o => o.rack && (!rack_id || o.id === String(rack_id).toUpperCase())).forEach(o =>
        o.rack.slots.forEach(s => { if (!s.occupied && (!level || s.level === +level)) out.push({ rack: o.id, bay: s.bay, level: s.level, side: s.side, pos: s.pos, center: s.center }); }));
      return { count: out.length, slots: out.slice(0, limit), truncated: out.length > limit };
    },
    get_aisles: () => ({ aisles: S.aisles }),
    get_doors: () => ({ doors: S.doors }),
    list_spaces: () => ({ spaces: (S.spaces || []).map(s => ({ id: s.id, area_ft2: s.area_ft2, objects: s.objects, clutter: s.clutter, connects_to: s.connects_to })) }),
    distance_between: ({ a, b }) => { const A = byId[String(a).toUpperCase()], B = byId[String(b).toUpperCase()]; if (!A || !B) return { error: 'unknown id' };
      const c = Math.hypot(...A.centroid.map((v, k) => v - B.centroid[k]));
      return { a: A.id, b: B.id, surface_gap_ft: r1(gap(A, B)), centroid_distance_ft: r1(c) }; },
    objects_near: ({ x, y, radius = 10 }) => ({ objects: S.objects.map(o => {
      const dx = Math.max(0, o.bbox_min[0] - x, x - o.bbox_max[0]), dy = Math.max(0, o.bbox_min[1] - y, y - o.bbox_max[1]);
      return { ...slim(o), distance_ft: r1(Math.hypot(dx, dy)) }; }).filter(o => o.distance_ft <= radius).sort((p, q) => p.distance_ft - q.distance_ft) }),
    clearance_at: ({ x, y }) => { const i = Math.floor((x - ox) / cell), j = Math.floor((y - oy) / cell);
      if (i < 0 || j < 0 || i >= nx || j >= ny) return { error: 'outside scan' };
      const h = topDm[j * nx + i] / 10 * FT, cm = ovCm ? ovCm[j * nx + i] : 65535, ov = cm < 65535 ? cm / 100 * FT : null;
      const out = { x, y, top_of_objects_ft: r1(h), floor_occupied: !!occ(i, j) };
      if (ov !== null && ov < S.envelope.clear_height) Object.assign(out, { lowest_overhead_ft: r1(ov), free_height_ft: r1(ov - h), free_height_to_roof_ft: r1(S.envelope.clear_height - h) });
      else out.free_height_ft = r1(S.envelope.clear_height - h);
      return out; },
    list_systems: ({ type } = {}) => ({ systems: (S.systems || []).filter(s => !type || s.type === type || s.label.toLowerCase().includes(String(type).toLowerCase())).map(s => sysView(s, false)),
      note: 'lengths_by_size: run length (ft) per size; lowest_elev_ft: underside of the lowest element above the floor' }),
    get_system: ({ id }) => { const s = sysById[String(id).toUpperCase()]; return s ? sysView(s, true) : { error: 'unknown system ' + id }; },
    lowest_overhead: ({ x0, y0, x1, y1, aisle } = {}) => {
      if (aisle) { const a = S.aisles.find(a => a.id === String(aisle).toUpperCase()); if (!a) return { error: 'unknown aisle ' + aisle };
        [x0, x1] = a.x_range; [y0, y1] = a.y_range; }
      if ([x0, y0, x1, y1].some(v => v === undefined)) return { error: 'give x0, y0, x1, y1 or an aisle id' };
      let best = null;
      for (const o of S.objects) { if (!o.mep || o.class === 'hanger' || o.bbox_min[2] < 7.2) continue;
        if (o.bbox_max[0] < x0 || o.bbox_min[0] > x1 || o.bbox_max[1] < y0 || o.bbox_min[1] > y1) continue;
        const z = o.mep.bottom_elev_ft ?? o.bbox_min[2]; if (!best || z < best[0]) best = [z, o]; }
      return best ? { area_ft: [x0, y0, x1, y1], aisle, lowest_overhead_ft: r1(best[0]), element: slim(best[1]) }
        : { area_ft: [x0, y0, x1, y1], aisle, lowest_overhead_ft: null, note: 'no MEP over this area' }; },
    find_free_floor: ({ width, depth, limit = 5 }) => {
      const sat = new Int32Array((nx + 1) * (ny + 1));
      for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++)
        sat[(j + 1) * (nx + 1) + i + 1] = occ(i, j) + sat[j * (nx + 1) + i + 1] + sat[(j + 1) * (nx + 1) + i] - sat[j * (nx + 1) + i];
      const sum = (i, j, w, h) => sat[(j + h) * (nx + 1) + i + w] - sat[j * (nx + 1) + i + w] - sat[(j + h) * (nx + 1) + i] + sat[j * (nx + 1) + i];
      const taken = new Uint8Array(nx * ny), res = [], step = Math.max(1, Math.round(1 / cell));
      for (const [W, D] of [[width, depth], [depth, width]]) {
        const w = Math.ceil(W / cell) + 2, h = Math.ceil(D / cell) + 2;
        for (let j = 0; j + h <= ny && res.length < limit; j += step) for (let i = 0; i + w <= nx && res.length < limit; i += step) {
          if (sum(i, j, w, h)) continue; let clash = false;
          for (let jj = j; jj < j + h && !clash; jj++) for (let ii = i; ii < i + w; ii++) if (taken[jj * nx + ii]) { clash = true; break; }
          if (clash) continue; for (let jj = j; jj < j + h; jj++) for (let ii = i; ii < i + w; ii++) taken[jj * nx + ii] = 1;
          res.push({ x_min: r1(ox + (i + 1) * cell), y_min: r1(oy + (j + 1) * cell), x_max: r1(ox + (i + 1) * cell + W), y_max: r1(oy + (j + 1) * cell + D) });
        }
      }
      return { requested_ft: { width, depth }, found: res.length, areas: res };
    },
    check_vehicle_routes: ({ vehicle_width, safety_margin = 1 }) => {
      const need = +vehicle_width + 2 * +safety_margin;
      return { vehicle_width_ft: vehicle_width, safety_margin_ft: safety_margin,
        aisles: S.aisles.map(a => ({ id: a.id, between: a.between, width: a.width, effective_width: a.effective_width, obstructions: a.obstructions,
          passable_nominal: a.width >= need, passable_now: a.effective_width >= need })),
        doors: S.doors.map(d => ({ id: d.id, width: d.width, height: d.height, passable: d.width >= need })) };
    },
  };
  const schema = (props, req = []) => ({ type: 'object', properties: props, required: req });
  const N = { type: 'number' }, Sx = { type: 'string' };
  const DEFS = [
    ['get_scene_summary', 'Overview: envelope, class counts, racks, totals, free floor area (ft, ft²).', schema({})],
    ['list_objects', 'List detected objects, optionally by class (column, rack, forklift, pallet).', schema({ class: Sx })],
    ['get_object', 'Full details of one object by id (e.g. R2, F1, P3, M12). Lengths in feet. MEP elements (M ids) carry size, length, elevations (ft above floor), system, connects_to, supported_by.', schema({ id: Sx }, ['id'])],
    ['rack_utilization', 'Pallet-slot occupancy per rack, overall and by level. Optional rack id and level (1 = floor level).', schema({ id: Sx, level: N })],
    ['find_empty_slots', 'List empty pallet positions, optionally for one rack and/or level.', schema({ rack_id: Sx, level: N, limit: N })],
    ['get_aisles', 'Aisles between rack rows: width, length, obstructions, effective width (ft).', schema({})],
    ['get_doors', 'Openings in walls (dock doors): width and height (ft).', schema({})],
    ['list_spaces', 'Spaces (zones) with area (ft²), objects, clutter and connections.', schema({})],
    ['distance_between', 'Surface gap and centroid distance between two objects (ft).', schema({ a: Sx, b: Sx }, ['a', 'b'])],
    ['objects_near', 'Objects within radius (ft) of a floor position x, y (ft).', schema({ x: N, y: N, radius: N }, ['x', 'y'])],
    ['clearance_at', 'Height of objects and free height at x, y (ft): up to the lowest MEP overhead when there is one, else to the ceiling.', schema({ x: N, y: N }, ['x', 'y'])],
    ['list_systems', 'MEP systems overhead: fire protection (sprinkler), HVAC supply / return air, electrical (tray, conduit), lighting, plumbing; counts, sizes, run length by size (ft), lowest elevation (ft).', schema({ type: Sx })],
    ['get_system', 'One MEP system by id (FP1, HS1, HR1, EL1, LT1, PL1) with every element: size, length, bottom elevation (ft).', schema({ id: Sx }, ['id'])],
    ['lowest_overhead', 'Lowest MEP underside (ft above floor) over a floor rectangle x0, y0, x1, y1 (ft) or over an aisle id (A2), with the element that sets it.', schema({ x0: N, y0: N, x1: N, y1: N, aisle: Sx })],
    ['find_free_floor', 'Open floor rectangles of width x depth feet (staging areas).', schema({ width: N, depth: N, limit: N }, ['width', 'depth'])],
    ['check_vehicle_routes', 'Which aisles and doors a vehicle of the given width (ft) passes, nominal and with current obstructions. Default margin 1 ft each side.', schema({ vehicle_width: N, safety_margin: N }, ['vehicle_width'])],
  ];
  return { T, DEFS, byId };
}

// Imperial formatting: 11.3 -> 11′ 4″
function ftIn(ft) {
  const neg = ft < 0; let t = Math.round(Math.abs(ft) * 12); const f = Math.floor(t / 12), i = t % 12;
  return `${neg ? '-' : ''}${f}′${i ? ` ${i}″` : ''}`;
}
if (typeof module !== 'undefined') module.exports = { makeTools, ftIn };
