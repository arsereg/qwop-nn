// Injected into the real QWOP page (via Playwright add_init_script).
// The patched QWOP.min.js stores the game instance on window.__qwop.
// This harness can:
//   * take over the game loop and step the Box2D physics as fast as possible (training)
//   * drive the live, rendered game in real time with a policy (watch mode)
(function () {
  const DT = 0.04; // the game always steps Box2D with a fixed 0.04 s
  const SPEED_CAP = 3.0;  // m/s that earns the full speed bonus (faster than any known QWOP run)
  // Torso x (Box2D units, metres x 10) of the 100 m line: l.sandPitAt 20000 px / worldScale 20.
  // The game itself only ends the race when a FOOT lands past the line, so a runner that
  // knee-shuffles would carry on past 100 m forever. Crossing the line is the finish here.
  const FINISH_X = 1000;
  const SCREEN_W = 640, WORLD_SCALE = 20; // game constants l.screenWidth / l.worldScale (verified in QWOP.min.js)
  const BODY_NAMES = ["torso", "head", "leftThigh", "rightThigh", "leftCalf", "rightCalf",
    "leftFoot", "rightFoot", "leftArm", "rightArm"];

  // Feature vector exposed to the evolved programs (keep in sync with gp.py TERMINALS).
  const FEATURE_NAMES = [
    "T",      // 0 time since start (s)
    "S1",     // 1 sin oscillator, period ~0.8 s
    "C1",     // 2 cos oscillator, period ~0.8 s
    "S2",     // 3 sin oscillator, period ~1.6 s
    "TA",     // 4 torso angle (relative to start)
    "TW",     // 5 torso angular velocity
    "VX",     // 6 torso horizontal velocity
    "VY",     // 7 torso vertical velocity (positive = up)
    "TH",     // 8 torso height change (positive = higher than start)
    "HH",     // 9 head height above torso
    "LH",     // 10 left hip angle   (thigh - torso)
    "RH",     // 11 right hip angle
    "LK",     // 12 left knee angle  (calf - thigh)
    "RK",     // 13 right knee angle
    "LF",     // 14 left foot height (positive = up from start)
    "RF",     // 15 right foot height
    "DH",     // 16 hip difference LH - RH
  ];

  // Drawing order for the visualization (back limbs first).
  const POLY_NAMES = ["leftArm", "leftForearm", "leftThigh", "leftCalf", "leftFoot", "torso", "head",
    "rightThigh", "rightCalf", "rightFoot", "rightArm", "rightForearm"];

  function body(g, name) { return g[name]._components.get("physicsBody", false).body; }

  const QH = {
    DT, FEATURE_NAMES,
    ready() {
      const g = window.__qwop;
      return !!(g && g.doneLoading && g.torso);
    },

    // Prepare a loaded game for headless training: stop the renderer and own the loop.
    takeover() {
      const g = window.__qwop;
      if (g.__origUpdate) return true;
      g.__origUpdate = g.update;
      g.update = function () { };              // luxe keeps calling this; ignore it
      window.requestAnimationFrame = function () { return 0; }; // stop rendering entirely
      g.mute = true;
      if (!g.firstClick) {
        g.firstClick = true;
        try { g.intro.destroy(); } catch (e) { }
        try { g.blackSquare.set_pos({ x: -1e4, y: -1e4 }); } catch (e) { }
      }
      return true;
    },

    // Deterministic reset (verified: same score regardless of episode order/browser).
    //  * reset() ends with one update(), which applies whatever keys were still held
    //    when the previous attempt ended (hip limits + motor speeds). That leaked into
    //    the next attempt -> release all keys first. (This was the measured cause.)
    //  * Precaution: rebuild everything in a brand-new Box2D world, in the same order
    //    every time, so no solver/contact state can carry over either.
    _reset(g) {
      g.QDown = g.WDown = g.ODown = g.PDown = false;
      const upd = g.update, realUpdate = g.__origUpdate || g.__liveOrig || upd;
      const createPlayer = g.create_player;
      // 1. game reset with player creation + its trailing update() disabled
      g.create_player = function () { };
      g.update = function () { };
      g.reset();
      g.create_player = createPlayer;
      // 2. fresh world, static bodies re-created at their original positions
      const old = g.m_world;
      const grav = old.m_gravity;
      const World = old.__class__, Vec2 = grav.__class__;   // Haxe classes (no .constructor)
      const world = new World(new Vec2(grav.x, grav.y), true);
      world.setContactListener(old.m_contactManager.m_contactListener);
      const statics = g.floorSprites.map((s, i) => [s, i * SCREEN_W / WORLD_SCALE, 10.74275]);
      statics.push([g.block, -39.996249999999996, 2.10625]);
      for (const [sprite, x, y] of statics) {
        const c = sprite._components.get("physicsBody", false);
        old.destroyBody(c.body);
        c.world = world;
        c.onadded();
        c.setPosition(x, y);
        c.setAngle(0);
      }
      g.m_world = world;
      // 3. runner + hurdle in the new world, then the game's own first update (as reset() does)
      g.create_player();
      realUpdate.call(g, 0.03333333333333333);
      g.update = upd;
      g.scoreTime = 0;
      g.QDown = g.WDown = g.ODown = g.PDown = false;
      const t = body(g, "torso"), lf = body(g, "leftFoot"), rf = body(g, "rightFoot");
      this._init = {
        ta: t.getAngle(), ty: t.getWorldCenter().y,
        lfy: lf.getWorldCenter().y, rfy: rf.getWorldCenter().y,
      };
    },

    features(g, time, out) {
      const t = body(g, "torso"), h = body(g, "head");
      const lt = body(g, "leftThigh"), rt = body(g, "rightThigh");
      const lc = body(g, "leftCalf"), rc = body(g, "rightCalf");
      const lf = body(g, "leftFoot"), rf = body(g, "rightFoot");
      const tc = t.getWorldCenter(), v = t.getLinearVelocity();
      const ta = t.getAngle();
      const i0 = this._init;
      out[0] = time;
      out[1] = Math.sin(time * 7.853981);
      out[2] = Math.cos(time * 7.853981);
      out[3] = Math.sin(time * 3.926990);
      out[4] = ta - i0.ta;
      out[5] = t.m_angularVelocity;
      out[6] = v.x;
      out[7] = -v.y;
      out[8] = -(tc.y - i0.ty);
      out[9] = -(h.getWorldCenter().y - tc.y);
      out[10] = lt.getAngle() - ta;
      out[11] = rt.getAngle() - ta;
      out[12] = lc.getAngle() - lt.getAngle();
      out[13] = rc.getAngle() - rt.getAngle();
      out[14] = -(lf.getWorldCenter().y - i0.lfy);
      out[15] = -(rf.getWorldCenter().y - i0.rfy);
      out[16] = out[10] - out[11];
      return out;
    },

    applyAction(g, a, b, thr) {
      // Tree A drives the thighs/arms (Q vs W), tree B the calves (O vs P).
      g.QDown = a > thr; g.WDown = a < -thr;
      g.ODown = b > thr; g.PDown = b < -thr;
    },

    compile(src) {
      // Two program forms:
      //  * GP:  body of function(f){ ...; return [a, b]; }
      //  * NN:  "//factory" source that returns such a function (weights are created
      //         once, and the policy exposes .acts = [inputs, hidden1, hidden2, ...])
      if (src.startsWith("//factory")) return new Function(src)();
      return new Function("f", src);
    },

    // Polygon outlines of every body part (world coordinates), for visualization.
    polygons(g) {
      const out = [];
      for (const name of POLY_NAMES) {
        const b = body(g, name), s = b.m_fixtureList.m_shape, pts = [];
        for (let i = 0; i < s.m_vertexCount; i++) {
          const p = b.getWorldPoint(s.m_vertices[i]);
          pts.push(Math.round(p.x * 100) / 100, Math.round(p.y * 100) / 100);
        }
        out.push(pts);
      }
      return out;
    },

    // Run one episode and record everything needed to replay it on the dashboard:
    // body polygons, keys pressed, and (for neural nets) every layer's activations.
    traceEpisode(src, opts) {
      const g = window.__qwop;
      const fn = this.compile(src);
      this._reset(g);
      const f = new Float64Array(FEATURE_NAMES.length);
      const r2 = v => Math.round(v * 100) / 100;
      const frames = [];
      const maxSteps = Math.min(opts.maxSteps, opts.traceSteps || 1500);
      let best = -1e9, bestStep = 0, step, crossed = false;
      // Ground line = lowest foot vertex at the start (y grows downward in Box2D).
      let ground = -1e9;
      const polys0 = this.polygons(g);
      for (const k of ["leftFoot", "rightFoot"]) {
        const p = polys0[POLY_NAMES.indexOf(k)];
        for (let i = 1; i < p.length; i += 2) ground = Math.max(ground, p[i]);
      }
      for (step = 0; step < maxSteps; step++) {
        this.features(g, step * DT, f);
        let r; try { r = fn(f); } catch (e) { r = [0, 0]; }
        let a = +r[0], b = +r[1];
        if (!isFinite(a)) a = 0; if (!isFinite(b)) b = 0;
        this.applyAction(g, a, b, opts.threshold);
        const keys = (g.QDown ? "Q" : "") + (g.WDown ? "W" : "") + (g.ODown ? "O" : "") + (g.PDown ? "P" : "");
        frames.push({
          keys, out: [r2(a), r2(b)],
          acts: fn.acts ? fn.acts.map(l => Array.from(l, r2)) : null,
          body: this.polygons(g),
          x: r2(body(g, "torso").getWorldCenter().x / 10),
        });
        g.__origUpdate.call(g, DT);
        const x = body(g, "torso").getWorldCenter().x;
        if (x > best + 0.05) { best = x; bestStep = step; }
        if (x >= FINISH_X && !g.fallen) { crossed = true; break; }
        if (g.fallen || g.jumpLanded || g.gameEnded) break;
        if (step - bestStep > opts.stallSteps) break;
      }
      frames.push({ keys: "", out: [0, 0], acts: frames.length ? frames[frames.length - 1].acts : null,
                    body: this.polygons(g), x: r2(body(g, "torso").getWorldCenter().x / 10) });
      return {
        trace: true, frames, ground, features: FEATURE_NAMES, dt: DT,
        weights: fn.weights || null, layers: fn.layers || null,
        distance: body(g, "torso").getWorldCenter().x / 10, fell: !!g.fallen,
        finished: (crossed || !!g.jumpLanded) && !g.fallen, steps: step + 1,
      };
    },

    // Run one full episode in fast (non-rendered) mode and return stats.
    runEpisode(src, opts) {
      const g = window.__qwop;
      const maxSteps = opts.maxSteps, stall = opts.stallSteps, thr = opts.threshold;
      let fn;
      try { fn = this.compile(src); } catch (e) { return { fitness: -100, distance: 0, error: String(e) }; }
      this._reset(g);
      const f = new Float64Array(FEATURE_NAMES.length);
      let best = -1e9, bestStep = 0, step = 0, keyChanges = 0, prevKeys = 0, crossed = false;
      const x0 = body(g, "torso").getWorldCenter().x;
      for (step = 0; step < maxSteps; step++) {
        const time = step * DT;
        this.features(g, time, f);
        let r;
        try { r = fn(f); } catch (e) { r = [0, 0]; }
        let a = +r[0], b = +r[1];
        if (!isFinite(a)) a = 0; if (!isFinite(b)) b = 0;
        this.applyAction(g, a, b, thr);
        const keys = (g.QDown ? 1 : 0) | (g.WDown ? 2 : 0) | (g.ODown ? 4 : 0) | (g.PDown ? 8 : 0);
        if (keys !== prevKeys) { keyChanges++; prevKeys = keys; }
        g.__origUpdate.call(g, DT);
        const x = body(g, "torso").getWorldCenter().x;
        if (x > best + 0.05) { best = x; bestStep = step; }
        if (x >= FINISH_X && !g.fallen) { crossed = true; break; }
        if (g.fallen || g.jumpLanded || g.gameEnded) break;
        if (step - bestStep > stall) break;
      }
      const tor = body(g, "torso");
      const xEnd = tor.getWorldCenter().x;
      const distance = xEnd / 10;            // same as the game's "metres"
      const bestDist = best / 10;
      const time = (step + 1) * DT;
      const finished = (crossed || !!g.jumpLanded) && !g.fallen;
      const fell = !!g.fallen;
      // Fitness (in metres). The race is 100 m: the goal is to finish it, then to finish fast.
      //  1. distance actually reached (at most 100 m), -1 m for crashing
      //  2. + speed bonus: average speed until the furthest point was reached, worth up to
      //     `speedWeight` metres (default 10) at SPEED_CAP m/s, so a faster runner can beat
      //     one that got a little further by crawling
      //  3. finishing the 100 m always beats not finishing (110+), and among finishers the
      //     faster time wins: 110 + 1000 / seconds (50 s -> 130, 100 s -> 120).
      const reachTime = Math.max((bestStep + 1) * DT, 1);
      const avgSpeed = Math.max(bestDist, 0) / reachTime;              // m/s
      const speedBonus = (opts.speedWeight ?? 10) * Math.min(avgSpeed, SPEED_CAP) / SPEED_CAP;
      let fitness = Math.max(distance, 0.8 * bestDist) + speedBonus;
      if (fell) fitness -= 1.0;
      if (finished) fitness = 110 + 1000 / Math.max(time, 1);
      return {
        fitness, distance: finished ? Math.min(distance, 100) : distance,
        bestDist, time, fell, finished, steps: step + 1, keyChanges,
        avgSpeed: finished ? 100 / time : avgSpeed, speedBonus: finished ? 0 : speedBonus,
      };
    },

    runBatch(srcs, opts) {
      const out = [];
      for (const s of srcs) out.push(opts.trace ? this.traceEpisode(s, opts) : this.runEpisode(s, opts));
      return out;
    },

    // --- Watch mode: drive the live rendered game in real time --------------
    startLive(src, thr) {
      const g = window.__qwop;
      const fn = this.compile(src);
      if (!g.__liveOrig) g.__liveOrig = g.update;
      const orig = g.__liveOrig;
      const self = this;
      const f = new Float64Array(FEATURE_NAMES.length);
      if (!g.firstClick) {
        g.firstClick = true;
        try { g.intro.destroy(); } catch (e) { }
        try { g.blackSquare.set_pos({ x: -1e4, y: -1e4 }); } catch (e) { }
      }
      g.update = orig; this._reset(g);
      let step = 0, last = performance.now(), acc = 0;
      self.liveState = { step: 0, done: false, score: 0 };
      g.update = function (dt) {
        // Pace physics to real time: one 0.04 s step per 40 ms of wall clock.
        const now = performance.now();
        acc += Math.min(now - last, 250) / 1000 * (self.liveSpeed || 1); last = now;
        if (acc < DT) return;
        acc -= DT;
        if (!g.gameEnded && !g.pause) {
          self.features(g, step * DT, f);
          let r; try { r = fn(f); } catch (e) { r = [0, 0]; }
          let a = +r[0], b = +r[1];
          if (!isFinite(a)) a = 0; if (!isFinite(b)) b = 0;
          self.applyAction(g, a, b, thr);
          step++;
        }
        orig.call(g, dt);
        const crossed = !g.fallen && body(g, "torso").getWorldCenter().x >= FINISH_X;
        if (crossed && !g.gameEnded) { self.applyAction(g, 0, 0, thr); g.gameEnded = true; }
        self.liveState = { step, done: !!g.gameEnded, score: crossed ? 100 : g.score,
                           fell: !!g.fallen, finished: crossed || (!!g.jumpLanded && !g.fallen) };
      };
      return true;
    },
  };
  window.QH = QH;
})();
