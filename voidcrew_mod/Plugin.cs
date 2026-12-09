using System;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Net;
using System.Text;
using System.Threading;
using BepInEx;
using BepInEx.Configuration;
using BepInEx.Logging;
using HarmonyLib;
using UnityEngine;

namespace IsmoLink
{
    /// <summary>
    /// Client-side only: reads game state and sends it to the Ismo bot over
    /// localhost. Changes nothing in the game and sends nothing to other players.
    /// </summary>
    [BepInPlugin("ismo.voidcrew.link", "Ismo Link", "1.2.0")]
    public class Plugin : BaseUnityPlugin
    {
        internal static ManualLogSource Log;
        internal static ConfigEntry<string> Url;
        internal static ConfigEntry<string> AgentUrl;

        void Awake()
        {
            Log = Logger;
            Url = Config.Bind("General", "Url", "http://127.0.0.1:8765/event",
                "Where to POST game events (the Ismo bot). Empty = don't send (e.g. on the AI's second PC).");
            AgentUrl = Config.Bind("General", "AgentUrl", "http://127.0.0.1:8766/telemetry",
                "Where to POST player position/stations (the AI agent on this PC). Empty = off.");
            Sender.Start();

            var harmony = new Harmony("ismo.voidcrew.link");
            Hooks.Apply(harmony);

            // Own hidden object for polling: survives scene loads.
            var go = new GameObject("IsmoLinkPoller");
            DontDestroyOnLoad(go);
            go.hideFlags = HideFlags.HideAndDontSave;
            go.AddComponent<Poller>();
            go.AddComponent<Telemetry>();

            Log.LogInfo("Ismo Link loaded, sending to " + Url.Value);
            Sender.Send(Json.Obj("type", "mod_loaded"));
        }
    }

    /// <summary>Already-built JSON (array/object) to embed as a value in Json.Obj.</summary>
    internal class RawJson
    {
        public readonly string Text;
        public RawJson(string text) { Text = text; }
        public static RawJson Array(IEnumerable<string> items) => new RawJson("[" + string.Join(",", items) + "]");
        public static RawJson Vec(Vector3 v) =>
            new RawJson("[" + string.Join(",", new[] { v.x, v.y, v.z }.Select(f => f.ToString("0.###", CultureInfo.InvariantCulture))) + "]");
    }

    /// <summary>Tiny JSON builder (string/number/bool values, RawJson for nested).</summary>
    internal static class Json
    {
        public static string Obj(params object[] kv)
        {
            var sb = new StringBuilder("{");
            for (int i = 0; i + 1 < kv.Length; i += 2)
            {
                if (i > 0) sb.Append(',');
                sb.Append(Str(kv[i].ToString())).Append(':');
                object v = kv[i + 1];
                if (v == null) sb.Append("null");
                else if (v is RawJson raw) sb.Append(raw.Text);
                else if (v is bool b) sb.Append(b ? "true" : "false");
                else if (v is int || v is long) sb.Append(Convert.ToString(v, CultureInfo.InvariantCulture));
                else if (v is float || v is double) sb.Append(Convert.ToDouble(v).ToString("0.###", CultureInfo.InvariantCulture));
                else sb.Append(Str(v.ToString()));
            }
            return sb.Append('}').ToString();
        }

        static string Str(string s)
        {
            var sb = new StringBuilder("\"");
            foreach (char c in s)
            {
                switch (c)
                {
                    case '"': sb.Append("\\\""); break;
                    case '\\': sb.Append("\\\\"); break;
                    case '\n': sb.Append("\\n"); break;
                    case '\r': break;
                    default:
                        if (c < ' ') sb.Append(' ');
                        else sb.Append(c);
                        break;
                }
            }
            return sb.Append('"').ToString();
        }
    }

    /// <summary>Background thread that POSTs events; the game thread never waits on the network.</summary>
    internal static class Sender
    {
        // One queue + thread per destination, so a slow/missing agent never delays bot events.
        static readonly Channel events = new Channel(() => Plugin.Url.Value, "IsmoLinkSender");
        static readonly Channel agent = new Channel(() => Plugin.AgentUrl.Value, "IsmoLinkAgent", Telemetry.OnAgentReply);

        public static void Start()
        {
            events.Start();
            agent.Start();
        }

        /// <summary>Game event for the Ismo bot.</summary>
        public static void Send(string json) => events.Send(json);

        /// <summary>Telemetry for the local AI agent.</summary>
        public static void SendAgent(string json) => agent.Send(json);
    }

    internal class Channel
    {
        readonly BlockingCollection<string> queue = new BlockingCollection<string>(100);
        readonly Func<string> url;
        readonly string name;
        readonly Action<string> onReply;
        DateTime quietUntil = DateTime.MinValue;

        public Channel(Func<string> url, string name, Action<string> onReply = null)
        {
            this.url = url; this.name = name; this.onReply = onReply;
        }

        public void Start()
        {
            var t = new Thread(Run) { IsBackground = true, Name = name };
            t.Start();
        }

        public void Send(string json)
        {
            if (string.IsNullOrEmpty(url())) return;
            queue.TryAdd(json); // drop if the receiver is unreachable and the queue is full
        }

        void Run()
        {
            foreach (var json in queue.GetConsumingEnumerable())
            {
                if (DateTime.UtcNow < quietUntil) continue; // receiver not running: don't spam
                try
                {
                    var req = (HttpWebRequest)WebRequest.Create(url());
                    req.Method = "POST";
                    req.ContentType = "application/json";
                    req.Timeout = 2000;
                    byte[] body = Encoding.UTF8.GetBytes(json);
                    req.ContentLength = body.Length;
                    using (var s = req.GetRequestStream()) s.Write(body, 0, body.Length);
                    using (var resp = req.GetResponse())
                    {
                        if (onReply != null)
                            using (var r = new StreamReader(resp.GetResponseStream(), Encoding.UTF8))
                                onReply(r.ReadToEnd());
                    }
                }
                catch (Exception)
                {
                    quietUntil = DateTime.UtcNow.AddSeconds(5);
                }
            }
        }
    }

    /// <summary>
    /// Reflection helpers: game types are found by name, never referenced.
    /// Lookups are cached: finding a type by name can scan every loaded assembly,
    /// and this runs on the game's main thread many times a second.
    /// </summary>
    internal static class G
    {
        static readonly Dictionary<string, Type> types = new Dictionary<string, Type>();
        static readonly Dictionary<(Type, string), Func<object, object>> getters =
            new Dictionary<(Type, string), Func<object, object>>();

        public static Type TypeByName(string name)
        {
            if (!types.TryGetValue(name, out var t))
                types[name] = t = AccessTools.TypeByName(name);   // null is cached too
            return t;
        }

        /// <summary>Field or property reader for a type (incl. private/base members), cached; null if none.</summary>
        static Func<object, object> Getter(Type type, string member)
        {
            var key = (type, member);
            if (getters.TryGetValue(key, out var g)) return g;
            g = null;
            var f = AccessTools.Field(type, member);
            if (f != null) g = o => f.GetValue(o);
            else
            {
                var p = AccessTools.Property(type, member);
                var getter = p?.GetGetMethod(true);
                if (getter != null) g = o => getter.Invoke(o, null);
            }
            getters[key] = g;
            return g;
        }

        public static object Get(object o, string member)
        {
            if (o == null) return null;
            try { return Getter(o.GetType(), member)?.Invoke(o); }
            catch (Exception) { return null; }
        }

        public static object Static(string typeName, string member)
        {
            var type = TypeByName(typeName);
            if (type == null) return null;
            try { return Getter(type, member)?.Invoke(null); }
            catch (Exception) { return null; }
        }

        public static float F(object v, float fallback = -1f)
        {
            try { return v == null ? fallback : Convert.ToSingle(v, CultureInfo.InvariantCulture); }
            catch (Exception) { return fallback; }
        }

        public static string Name(object o)
        {
            if (o == null) return "";
            if (o is Component c && c) return c.gameObject.name.Replace("(Clone)", "").Trim();
            return o.ToString();
        }
    }

    /// <summary>Harmony hooks for one-off events.</summary>
    internal static class Hooks
    {
        public static void Apply(Harmony h)
        {
            Patch(h, "PlayerShipDeathSequence", "OnPlayerShipDeathInitiated", nameof(ShipDestroyed));
            Patch(h, "CG.Game.Player.Player", "Die", nameof(PlayerDied));
            Patch(h, "CG.Game.Player.Player", "NetworkNotifyDeath", nameof(PlayerDied));
            Patch(h, "CG.Game.Scenarios.Objective", "SetState", nameof(ObjectiveState));
            Patch(h, "Gameplay.NPC.AI.HpDrivenBossSignalResolver", "OnPhaseChanged", nameof(BossPhase));
            Patch(h, "PlayerMetricKillEnemyLocal", "OnSpaceObjectDestroyed", nameof(EnemyKilled));
            // Anything that drops loot when it dies (enemy ships, drones...): the
            // reliable kill signal. The metric hook above only runs in some modes.
            Patch(h, "Gameplay.Loot.LootOnDeathDropper", "OrbitObjectDestroyed", nameof(LootDropperKilled));
            // The ship's own alert system (speaker announcements + log messages).
            Patch(h, "CG.Ship.Status.AbstractShipStatusEvent", "Fire", nameof(ShipAlert));
            // Ship log lines shown in chat (Death / Destruction / Information).
            Patch(h, "Gameplay.Chat.TextChat", "OnLogEventSent", nameof(ShipLog));
        }

        static void ShipAlert(object __instance)
        {
            string message = "";
            try { message = Traverse.Create(__instance).Method("GetLogMessage").GetValue<string>() ?? ""; }
            catch (Exception) { }
            string asset = __instance is UnityEngine.Object uo && uo ? uo.name : "";
            Sender.Send(Json.Obj("type", "ship_alert",
                "event", asset,
                "cls", __instance?.GetType().Name ?? "",
                "message", message,
                "priority", G.Get(__instance, "EventPriority")?.ToString() ?? "",
                "log_type", G.Get(__instance, "EventType")?.ToString() ?? ""));
        }

        static void ShipLog(object[] __args)
        {
            object log = __args != null && __args.Length > 0 ? __args[0] : null;
            if (log == null) return;
            Sender.Send(Json.Obj("type", "ship_log",
                "message", G.Get(log, "Message") as string ?? "",
                "log_type", G.Get(log, "EventType")?.ToString() ?? ""));
        }

        static void LootDropperKilled(object[] __args)
        {
            object target = __args != null && __args.Length > 0 ? __args[0] : null;
            ReportKill(target);
        }

        static void Patch(Harmony h, string typeName, string method, string postfix)
        {
            try
            {
                var type = AccessTools.TypeByName(typeName);
                var target = type == null ? null : AccessTools.Method(type, method);
                if (target == null)
                {
                    Plugin.Log.LogWarning($"Hook skipped, not found: {typeName}.{method}");
                    return;
                }
                h.Patch(target, postfix: new HarmonyMethod(typeof(Hooks), postfix));
            }
            catch (Exception e)
            {
                Plugin.Log.LogWarning($"Hook failed: {typeName}.{method}: {e.Message}");
            }
        }

        static void ShipDestroyed()
        {
            Sender.Send(Json.Obj("type", "ship_destroyed"));
        }

        // Die runs on the dying player's own client, NetworkNotifyDeath on the
        // others; dedupe so each death is reported once.
        static readonly Dictionary<string, float> lastDeath = new Dictionary<string, float>();

        static void PlayerDied(object __instance, object[] __args)
        {
            string name = G.Get(__instance, "DisplayName") as string ?? G.Name(__instance);
            float now = Time.realtimeSinceStartup;
            if (lastDeath.TryGetValue(name, out float t) && now - t < 5f) return;
            lastDeath[name] = now;
            string cause = __args != null && __args.Length > 0 && __args[0] != null ? __args[0].ToString() : "";
            Sender.Send(Json.Obj("type", "player_died", "player", name, "cause", cause));
        }

        static void ObjectiveState(object __instance, object[] __args)
        {
            string state = __args != null && __args.Length > 0 && __args[0] != null ? __args[0].ToString() : "";
            if (state != "Started" && state != "Completed" && state != "Failed") return;
            // Readable title: the objective's info header, else its asset's display name.
            string name = G.Get(G.Get(__instance, "ObjectiveInfo"), "HeaderText") as string;
            if (string.IsNullOrEmpty(name)) name = G.Get(G.Get(__instance, "Asset"), "DisplayName") as string;
            Sender.Send(Json.Obj("type", "objective", "state", state, "name", name ?? ""));
        }

        static void BossPhase(object __instance, object[] __args)
        {
            int phase = __args != null && __args.Length > 0 ? Convert.ToInt32(__args[0]) : -1;
            Sender.Send(Json.Obj("type", "boss_phase", "phase", phase, "boss", G.Name(__instance)));
        }

        static void EnemyKilled(object[] __args)
        {
            object target = __args != null && __args.Length > 1 ? __args[1] : null;
            ReportKill(target);
        }

        static float lastKill;
        static void ReportKill(object target)
        {
            float now = Time.realtimeSinceStartup;
            if (now - lastKill < 2f) return;   // both kill hooks can fire for one death
            lastKill = now;
            string name = G.Get(target, "DisplayName") as string;
            if (string.IsNullOrEmpty(name)) name = G.Name(target);
            Sender.Send(Json.Obj("type", "enemy_killed", "target", name));
        }
    }

    /// <summary>Polls ship state twice a second and reports changes.</summary>
    internal class Poller : MonoBehaviour
    {
        static readonly float[] HullThresholds = { 0.75f, 0.5f, 0.25f, 0.1f };

        Type hullType, jumpType, shieldSysType;
        UnityEngine.Object hull, jump, shieldSys;
        // Per shield direction: last reported "down" state, and latest fraction.
        readonly Dictionary<string, bool> shieldDown = new Dictionary<string, bool>();
        readonly Dictionary<string, float> shieldFrac = new Dictionary<string, float>();
        float nextPoll, nextState, nextFind;
        int hullBucket = -1, breaches = -1;
        string jumpState, sector;
        float hullFrac = -1f;

        void Start()
        {
            hullType = AccessTools.TypeByName("CG.Ship.Repair.HullDamageController");
            jumpType = AccessTools.TypeByName("Gameplay.Ship.VoidJump.VoidJumpSystem");
            shieldSysType = AccessTools.TypeByName("CG.Ship.Shield.ShieldSystem");
        }

        /// <summary>The player ship's ShieldSystem: the one in the same hierarchy as the hull controller.</summary>
        UnityEngine.Object FindPlayerShieldSystem()
        {
            if (shieldSysType == null || !hull) return null;
            var hullRoot = ((Component)hull).transform.root;
            foreach (var o in FindObjectsOfType(shieldSysType))
                if (o is Component c && c.transform.root == hullRoot) return o;
            return null;
        }

        /// <summary>Shield down/restored per direction (Front/Right/Rear/Left).</summary>
        void PollShields()
        {
            if (!(G.Get(shieldSys, "_shields") is System.Collections.IEnumerable shields)) return;
            foreach (var s in shields)
            {
                string dir = G.Get(s, "direction")?.ToString();
                float hp = G.F(G.Get(s, "HitPoints")), max = G.F(G.Get(s, "MaxHitPointsValue"));
                if (dir == null || hp < 0 || max <= 0) continue;
                float frac = hp / max;
                shieldFrac[dir] = frac;
                bool wasDown = shieldDown.TryGetValue(dir, out bool d) && d;
                bool known = shieldDown.ContainsKey(dir);
                if (!wasDown && frac < 0.05f)
                {
                    if (known) Sender.Send(Json.Obj("type", "shield_down", "direction", dir));
                    shieldDown[dir] = true;
                }
                else if (wasDown && frac >= 0.6f)
                {
                    Sender.Send(Json.Obj("type", "shield_up", "direction", dir));
                    shieldDown[dir] = false;
                }
                else if (!known) shieldDown[dir] = frac < 0.05f;
            }
        }

        string ShieldSummary()
        {
            var parts = new List<string>();
            foreach (var kv in shieldFrac) parts.Add(kv.Key + ":" + Mathf.RoundToInt(kv.Value * 100));
            return string.Join(",", parts.ToArray());
        }

        void Update()
        {
            if (Time.unscaledTime < nextPoll) return;
            nextPoll = Time.unscaledTime + 0.5f;
            try { Poll(); }
            catch (Exception e) { Plugin.Log.LogDebug("poll: " + e.Message); }
        }

        void Poll()
        {
            if (Time.unscaledTime >= nextFind)
            {
                nextFind = Time.unscaledTime + 3f;
                if (!hull && hullType != null) { hull = FindObjectOfType(hullType); hullBucket = -1; breaches = -1; }
                if (!jump && jumpType != null) { jump = FindObjectOfType(jumpType); jumpState = null; }
                if (!shieldSys && hull) { shieldSys = FindPlayerShieldSystem(); shieldDown.Clear(); shieldFrac.Clear(); }
            }
            if (shieldSys) PollShields();

            // Hull HP: report crossing 75/50/25/10 % going down.
            if (hull)
            {
                hullFrac = G.F(G.Get(G.Get(hull, "_state"), "HpFraction"));
                if (hullFrac >= 0)
                {
                    int bucket = 0;
                    while (bucket < HullThresholds.Length && hullFrac <= HullThresholds[bucket]) bucket++;
                    if (hullBucket >= 0 && bucket > hullBucket)
                        Sender.Send(Json.Obj("type", "hull_low", "hull", hullFrac));
                    hullBucket = bucket;
                }

                int b = CountBreaches();
                if (breaches >= 0 && b > breaches)
                    Sender.Send(Json.Obj("type", "hull_breach", "breaches", b));
                if (b >= 0) breaches = b;
            }

            // Void jump phase changes.
            if (jump)
            {
                object state = G.Get(jump, "activeState");
                string name = state?.GetType().Name;
                if (name != null && name != jumpState)
                {
                    if (jumpState != null)
                        Sender.Send(Json.Obj("type", "void_jump", "state", name));
                    jumpState = name;
                }
            }

            // Sector changes.
            object mgr = G.Static("GameSessionManager", "Instance");
            object active = G.Get(mgr, "ActiveSector");
            // Readable name lives on the sector asset; GameSessionSector.Name is
            // often a placeholder like "Missing Description".
            string sec = G.Get(G.Get(active, "SectorAsset"), "DisplayName") as string;
            if (string.IsNullOrEmpty(sec) || sec.StartsWith("Missing")) sec = G.Get(active, "Name") as string;
            if (sec != null && sec.StartsWith("Missing")) sec = null;
            if (!string.IsNullOrEmpty(sec) && sec != sector)
            {
                if (sector != null)
                    Sender.Send(Json.Obj("type", "sector_entered", "sector", sec));
                sector = sec;
            }

            // Full snapshot every 5 s, so the bot always knows the situation.
            if (Time.unscaledTime >= nextState)
            {
                nextState = Time.unscaledTime + 5f;
                bool inHub = G.Get(mgr, "InHub") is bool h && h;
                bool inSession = G.Get(mgr, "HasActiveSession") is bool s && s;
                Sender.Send(Json.Obj("type", "state",
                    "in_session", inSession, "in_hub", inHub,
                    "hull", hull ? hullFrac : -1f, "breaches", breaches,
                    "void_jump", jumpState ?? "", "sector", sector ?? "",
                    "shields", ShieldSummary()));
            }
        }

        int CountBreaches()
        {
            try
            {
                var t = Traverse.Create(hull);
                int major = t.Method("NumberOfMajorBreaches").GetValue<int>();
                int minor = t.Method("NumberOfMinorBreaches").GetValue<int>();
                return major + minor;
            }
            catch (Exception) { return -1; }
        }
    }

    /// <summary>
    /// Read-only player telemetry for the AI agent, 10 times a second: where the local
    /// player is and looks, in the player ship's own coordinates (the ship moves through
    /// space, its interior doesn't), what they sit in and what's under the crosshair.
    /// Every 3 s also the ship's posts: every chair (helm, turrets...) with the spot to
    /// stand at to sit down.
    /// </summary>
    internal class Telemetry : MonoBehaviour
    {
        /// <summary>
        /// Send rate, set by the agent in its reply: high only while it records or
        /// walks, low otherwise, so the game doesn't pay for data nobody uses.
        /// </summary>
        internal static volatile float Hz = 2f;
        /// <summary>Agent has no station list (e.g. it restarted): send it on the next tick.</summary>
        internal static volatile bool StationsWanted;
        /// <summary>A UI button the agent asks to press (only while Ismo has that terminal open).</summary>
        internal static volatile string PendingUiAction;

        /// <summary>Agent's reply to a telemetry POST: {"hz": 10, "need_stations": true}. Sender thread.</summary>
        internal static void OnAgentReply(string body)
        {
            if (string.IsNullOrEmpty(body)) return;
            var m = System.Text.RegularExpressions.Regex.Match(body, "\"hz\"\\s*:\\s*([0-9.]+)");
            if (m.Success && float.TryParse(m.Groups[1].Value, NumberStyles.Float, CultureInfo.InvariantCulture, out float hz))
                Hz = hz;
            if (body.Contains("\"need_stations\": true") || body.Contains("\"need_stations\":true"))
                StationsWanted = true;
            if (body.Contains("set_exit_vector"))
                PendingUiAction = "set_exit_vector";
        }

        Type chairType;
        System.Reflection.MethodInfo isOnPlayerShip;
        float nextSend, nextStations, nextIdle;
        Transform stationsFrame;

        void Start()
        {
            chairType = G.TypeByName("ChairBase");
            var lpType = G.TypeByName("CG.Game.Player.LocalPlayer");
            if (lpType != null) isOnPlayerShip = AccessTools.Method(lpType, "IsOnPlayerShip");
        }

        void Update()
        {
            if (PendingUiAction != null)
            {
                var a = PendingUiAction;
                PendingUiAction = null;
                try { DoUiAction(a); }
                catch (Exception e) { Plugin.Log.LogDebug("ui action: " + e.Message); }
            }
            if (Time.unscaledTime < nextSend || string.IsNullOrEmpty(Plugin.AgentUrl.Value)) return;
            nextSend = Time.unscaledTime + 1f / Mathf.Clamp(Hz, 0.5f, 20f);
            try { Tick(); }
            catch (Exception e) { Plugin.Log.LogDebug("telemetry: " + e.Message); }
        }

        /// <summary>The player ship's moving platform: the frame all positions are given in.</summary>
        static Transform ShipFrame(out string shipName)
        {
            shipName = "";
            var ship = G.Get(G.Static("CG.Game.ClientGame", "Current"), "PlayerShip") as Component;
            if (!ship) return null;
            shipName = G.Name(ship);
            var plat = G.Get(ship, "Platform") as Component;
            return plat ? plat.transform : ship.transform;
        }

        void Tick()
        {
            var lp = G.Static("CG.Game.Player.LocalPlayer", "Instance") as Component;
            // In the hub (lobby) there's no ship to measure against: positions are in
            // world space, and "Hub" keys the agent's map like a ship name does.
            bool inHub = G.Static("GameSessionManager", "InHub") is bool hb && hb;
            string shipName = "Hub";
            Transform frame = inHub ? null : ShipFrame(out shipName);
            if (!lp || (!frame && !inHub))
            {
                if (Time.unscaledTime >= nextIdle)
                {
                    nextIdle = Time.unscaledTime + 1f;
                    Sender.SendAgent(Json.Obj("type", "player", "active", false));
                }
                return;
            }

            // View direction from the camera; position from the character's feet.
            var camCtl = G.Get(lp, "CamControl");
            var cam = G.Get(camCtl, "Transform") as Transform;
            if (!cam && camCtl is Component cc && cc) cam = cc.transform;
            Vector3 pos = frame ? frame.InverseTransformPoint(lp.transform.position) : lp.transform.position;
            Quaternion rot = (frame ? Quaternion.Inverse(frame.rotation) : Quaternion.identity) * (cam ? cam.rotation : lp.transform.rotation);
            Vector3 e = rot.eulerAngles;
            float pitch = e.x > 180f ? e.x - 360f : e.x;

            // Seated: the SittingInChair ability is active -> its chair's id (see ChairId).
            // Terminal open: the WorldUiTerminalControls ability is active.
            string seated = "";
            bool terminalOpen = false, inCloneTube = false;
            object loco = G.Get(lp, "Locomotion");
            if (G.Get(loco, "Abilities") is System.Collections.IEnumerable abilities)
                foreach (var ab in abilities)
                {
                    if (ab == null || !(G.Get(ab, "IsActive") is bool on && on)) continue;
                    string abName = ab.GetType().Name;
                    if (abName == "SittingInChair")
                        seated = ChairId(G.Get(ab, "Chair") as Component);
                    else if (abName == "WorldUiTerminalControls" || abName == "TerminalControls")
                        terminalOpen = true;
                    else if (abName == "InClonetube")
                        inCloneTube = true;   // just spawned: hold F to get out
                }
            // In a chair (helm free look) the view comes from the rendering camera,
            // not the walking camera controller (that one stays put).
            var mainCam = Camera.main;
            if (seated != "" && mainCam)
            {
                rot = (frame ? Quaternion.Inverse(frame.rotation) : Quaternion.identity) * mainCam.transform.rotation;
                e = rot.eulerAngles;
                pitch = e.x > 180f ? e.x - 360f : e.x;
            }

            // What the crosshair is on (the thing E/F would use).
            var hover = G.Get(G.Get(lp, "raycastHandler"), "Current") as Component;
            string hoverName = hover ? G.Name(hover) : "";
            string hoverType = hover ? hover.GetType().Name : "";
            string hoverOwner = hover ? G.Name(hover.transform.parent) : "";
            // The central computer has several sockets: say when it's the homunculus one.
            var hoverSocket = G.Get(G.Get(hover, "SocketActor"), "Socket");
            bool hoverHomunculusSocket = hoverSocket != null && HomunculusSockets.Contains(hoverSocket);
            string hoverSocketId = hoverSocket is Component hsc && hsc && frame ? SocketId(hsc, frame) : "";

            // What the player carries (left click picks up / puts into a socket).
            var payload = G.Get(lp, "Payload") as Component;
            string carrying = payload ? G.Name(payload) : "";

            // Diagnostics: after void travel "yaw" (camera controller) was seen ~200° off the
            // way W walks. The body's facing and the rendering camera, both in the ship frame,
            // show which source stays right.
            Quaternion inv = frame ? Quaternion.Inverse(frame.rotation) : Quaternion.identity;
            float bodyYaw = (inv * lp.transform.rotation).eulerAngles.y;
            float mainCamYaw = mainCam ? (inv * mainCam.transform.rotation).eulerAngles.y : -1f;

            bool onShip = false;
            try { onShip = isOnPlayerShip != null && (bool)isOnPlayerShip.Invoke(lp, null); } catch (Exception) { }

            Sender.SendAgent(Json.Obj("type", "player", "active", true,
                "t", Time.realtimeSinceStartup,
                "ship", shipName, "on_ship", onShip, "in_hub", inHub,
                "in_space", G.Get(lp, "IsInSpace") is bool sp && sp,
                "pos", RawJson.Vec(pos), "yaw", e.y, "pitch", pitch,
                "body_yaw", bodyYaw, "main_cam_yaw", mainCamYaw,
                "seated", seated, "terminal_open", terminalOpen, "in_clonetube", inCloneTube,
                "carrying", carrying, "carrying_homunculus", IsHomunculus(payload),
                "carrying_type", payload ? payload.GetType().Name : "",
                "hover", hoverName, "hover_type", hoverType, "hover_parent", hoverOwner,
                "hover_homunculus_socket", hoverHomunculusSocket, "hover_socket", hoverSocketId));

            // Chairs: a whole-scene search, so only when the ship changes, plus a slow
            // refresh (every 30 s) in case modules got built or the agent restarted.
            if (frame != stationsFrame || Time.unscaledTime >= nextStations || StationsWanted)
            {
                stationsFrame = frame;
                StationsWanted = false;
                nextStations = Time.unscaledTime + 5f;   // free chairs (hub) and the homunculus (ship) change often
                SendStations(frame, shipName);
            }
        }

        /// <summary>
        /// A chair's id, the same in the station list and in "seated": its module's name
        /// on the ship; hub chairs have no module, so name + rounded position.
        /// </summary>
        static string ChairId(Component chair)
        {
            if (!chair) return "";
            var module = G.Get(chair, "ConnectedModule") as Component;
            if (module) return G.Name(module);
            var p = chair.transform.position;
            return G.Name(chair) + "@" + Mathf.RoundToInt(p.x) + "," + Mathf.RoundToInt(p.y) + "," + Mathf.RoundToInt(p.z);
        }

        /// <summary>Hub: the chairs of the mission start zones (sitting there takes the crew to the ship).</summary>
        static HashSet<object> LaunchChairs()
        {
            var set = new HashSet<object>();
            var zoneType = G.TypeByName("CG.Client.Quests.Behaviours.QuestStartZone");
            if (zoneType == null) return set;
            foreach (var zone in FindObjectsOfType(zoneType))
                if (G.Get(zone, "takeoverChairs") is System.Collections.IEnumerable chairs)
                    foreach (var ch in chairs)
                        if (ch != null) set.Add(ch);
            return set;
        }

        void SendStations(Transform frame, string shipName)
        {
            if (chairType == null) return;
            // Ship: positions in the ship's frame, only its own chairs. Hub (no frame):
            // world positions, every chair, launch chairs marked with whether they're free.
            Func<Vector3, Vector3> local = v => frame ? frame.InverseTransformPoint(v) : v;
            var launch = frame ? new HashSet<object>() : LaunchChairs();
            var items = new List<string>();
            int occupied = 0;
            foreach (var o in FindObjectsOfType(chairType))
            {
                if (!(o is Component c) || !c || (frame && c.transform.root != frame.root)) continue;
                if (G.Get(o, "IsAvailable") is bool avail && !avail) occupied++;
                var module = G.Get(o, "ConnectedModule") as Component;
                var stand = G.Get(o, "UnseatedPoint") as Transform;
                var clicker = G.Get(o, "Clicker") as Component;
                items.Add(Json.Obj(
                    "chair", frame ? G.Name(c) : ChairId(c), "chair_type", o.GetType().Name,
                    "module", module ? G.Name(module) : "", "module_type", module ? module.GetType().Name : "",
                    "launch", launch.Contains(o), "free", !(G.Get(o, "IsAvailable") is bool av) || av,
                    "pos", RawJson.Vec(local(c.transform.position)),
                    "stand", stand ? RawJson.Vec(local(stand.position)) : null,
                    "clicker", clicker ? RawJson.Vec(local(clicker.transform.position)) : null));
            }
            if (!frame) AddLoadoutTerminals(items);
            else
            {
                AddHomunculusObjects(items, frame); AddVoidDrive(items, frame); AddHelm(items, frame, occupied);
                AddPayloadObjects(items, frame); AddAstralMap(items, frame); AddGravityScoops(items, frame);
            }
            Sender.SendAgent(Json.Obj("type", "stations", "ship", shipName, "stations", RawJson.Array(items)));
        }

        static bool IsHomunculus(Component c) =>
            c && (G.Name(c) + " " + c.GetType().Name).IndexOf("homunculus", StringComparison.OrdinalIgnoreCase) >= 0;

        /// <summary>
        /// Ship: the central computer's homunculus socket (full or empty) and every
        /// homunculus on board, in the ship's frame. "Alus kuntoon" = carry one into the socket.
        /// </summary>
        /// <summary>The central computers' homunculus sockets (refreshed with the object list).</summary>
        static readonly HashSet<object> HomunculusSockets = new HashSet<object>();

        static void AddHomunculusObjects(List<string> items, Transform frame)
        {
            var inComputer = new HashSet<object>();
            HomunculusSockets.Clear();
            var compType = G.TypeByName("CG.Ship.Modules.CentralShipComputerModule");
            if (compType != null)
                foreach (var m in FindObjectsOfType(compType))
                {
                    if (!(m is Component mc) || !mc || mc.transform.root != frame.root) continue;
                    var socket = G.Get(m, "HomunculusSocket") as Component;
                    if (!socket) continue;
                    HomunculusSockets.Add(socket);
                    var held = G.Get(socket, "Payload") as Component;
                    if (held) inComputer.Add(held);
                    var p = frame.InverseTransformPoint(socket.transform.position);
                    // The socket's own transform is at the computer's base (floor level);
                    // aim where the homunculus actually sits in the cradle.
                    var store = G.Get(socket, "CarryableStoreTransform") as Transform;
                    var aimAt = store ? frame.InverseTransformPoint(store.position) : p;
                    // Power: its switch (on the module's mediator) and whether it's on.
                    var medType = G.TypeByName("CG.Client.Ship.Modules.Mediators.CentralShipComputerMediator");
                    var mediator = medType != null ? mc.GetComponent(medType) : null;
                    var sw = G.Get(mediator, "PowerSwitch") as Component;
                    bool powered = G.Get(G.Get(G.Get(m, "ControlledPowerSystem"), "IsOn"), "Value") is bool pw && pw;
                    items.Add(Json.Obj("kind", "computer_socket", "chair", "ComputerSocket@" + Mathf.RoundToInt(p.x) + "," + Mathf.RoundToInt(p.y) + "," + Mathf.RoundToInt(p.z),
                        "module", "", "full", (bool)held, "held", held ? G.Name(held) : "", "powered", powered,
                        "switch", sw ? RawJson.Vec(frame.InverseTransformPoint(sw.transform.position)) : null,
                        "pos", RawJson.Vec(p), "stand", null, "clicker", RawJson.Vec(aimAt)));
                }
            var carryType = G.TypeByName("CG.Objects.CarryableObject");
            if (carryType == null) return;
            foreach (var o in FindObjectsOfType(carryType))
            {
                if (!(o is Component c) || !IsHomunculus(c)) continue;
                var p = frame.InverseTransformPoint(c.transform.position);
                items.Add(Json.Obj("kind", "homunculus", "chair", "Homunculus@" + Mathf.RoundToInt(p.x) + "," + Mathf.RoundToInt(p.y) + "," + Mathf.RoundToInt(p.z),
                    "name", G.Name(c), "module", "", "in_computer", inComputer.Contains(c),
                    "pos", RawJson.Vec(p), "stand", null, "clicker", RawJson.Vec(p)));
            }
        }

        /// <summary>
        /// Presses an astral map button for Ismo, like a click on it: only in the map he has
        /// open himself, and only when the button currently does that (state PlotVector =
        /// "set escape vector"). The button's own handler runs (sounds, confirm popup...).
        /// </summary>
        static void DoUiAction(string action)
        {
            if (action != "set_exit_vector") return;
            var type = G.TypeByName("UI.AstralMap.AstralMapController");
            if (type == null) return;
            foreach (var c in FindObjectsOfType(type))
            {
                if (!(G.Get(c, "_localPlayerInTerminal") is bool open && open)) continue;
                var display = G.Get(c, "_sectorDisplay");
                if (display == null || G.Get(display, "_state")?.ToString() != "PlotVector") continue;
                AccessTools.Method(display.GetType(), "ActionClicked")?.Invoke(display, null);
                Plugin.Log.LogInfo("Ismo: set escape vector on the astral map");
                return;
            }
        }

        /// <summary>Ship: the astral map terminal (its clicker, whether it's open, what its button does).</summary>
        static void AddAstralMap(List<string> items, Transform frame)
        {
            var type = G.TypeByName("UI.AstralMap.AstralMapController");
            if (type == null) return;
            foreach (var c in FindObjectsOfType(type))
            {
                var term = G.Get(c, "Terminal") as Component;
                if (!term || term.transform.root != frame.root) continue;
                var clicker = G.Get(term, "clicker") as Component;
                if (!clicker) continue;
                var p = frame.InverseTransformPoint(clicker.transform.position);
                var state = G.Get(G.Get(c, "_sectorDisplay"), "_state");
                items.Add(Json.Obj("kind", "astral_map", "chair", "AstralMap", "module", "",
                    "clicker_name", G.Name(clicker), "map_state", state != null ? state.ToString() : "",
                    "open", G.Get(c, "_localPlayerInTerminal") is bool o && o,
                    "pos", RawJson.Vec(p), "stand", null, "clicker", RawJson.Vec(p)));
            }
        }

        /// <summary>A socket's id: its position in the ship's frame (same in the object list and the crosshair).</summary>
        static string SocketId(Component socket, Transform frame) =>
            Key("Socket", frame.InverseTransformPoint(socket.transform.position));

        static void AddSocket(List<string> items, Transform frame, string kind, Component socket, string owner)
        {
            if (!socket) return;
            var held = G.Get(socket, "Payload") as Component;
            var p = frame.InverseTransformPoint(socket.transform.position);
            var store = G.Get(socket, "CarryableStoreTransform") as Transform;
            var aim = store ? frame.InverseTransformPoint(store.position) : p;
            items.Add(Json.Obj("kind", kind, "chair", SocketId(socket, frame), "module", "", "owner", owner,
                "full", (bool)held, "held", held ? G.Name(held) : "", "held_type", held ? held.GetType().Name : "",
                "pos", RawJson.Vec(p), "stand", null, "clicker", RawJson.Vec(aim)));
        }

        /// <summary>
        /// Ship: the fabricator's output socket, every payload launcher's loading socket and
        /// every shelf socket ("lataa ohjuksia": fabricator -> launcher, or shelf if it's full).
        /// </summary>
        static void AddPayloadObjects(List<string> items, Transform frame)
        {
            var fabType = G.TypeByName("CG.Ship.Modules.FabricatorModule");
            if (fabType != null)
                foreach (var m in FindObjectsOfType(fabType))
                    if (m is Component mc && mc && mc.transform.root == frame.root)
                        AddSocket(items, frame, "fabricator_socket", G.Get(m, "Socket") as Component, G.Name(mc));
            var launcherType = G.TypeByName("CG.Ship.Modules.PayloadLauncher.PayloadLauncherModule");
            if (launcherType != null)
                foreach (var m in FindObjectsOfType(launcherType))
                {
                    if (!(m is Component mc) || !mc || mc.transform.root != frame.root) continue;
                    if (!(G.Get(m, "Loaders") is System.Collections.IEnumerable loaders)) continue;
                    foreach (var loader in loaders)
                        if (G.Get(G.Get(loader, "socketProvider"), "Sockets") is System.Collections.IEnumerable socks)
                            foreach (var sock in socks)
                                AddSocket(items, frame, "launcher_socket", sock as Component, Key(G.Name(mc), frame.InverseTransformPoint(mc.transform.position)));
                }
            var shelfType = G.TypeByName("CG.Ship.Hull.CarryablesShelf");
            if (shelfType != null)
                foreach (var m in FindObjectsOfType(shelfType))
                {
                    if (!(m is Component mc) || !mc || mc.transform.root != frame.root) continue;
                    if (G.Get(m, "CarryablesSockets") is System.Collections.IEnumerable socks)
                        foreach (var sock in socks)
                            AddSocket(items, frame, "shelf_socket", sock as Component, G.Name(mc));
                }
            // Missiles lying loose on the ship (dropped, not in a socket or in anyone's hands).
            foreach (var tn in new[] { "Payload", "Code.Gameplay.Carryables.PayloadBattery" })
            {
                var payloadType = G.TypeByName(tn);
                if (payloadType == null) continue;
                foreach (var m in FindObjectsOfType(payloadType))
                {
                    if (!(m is Component pc) || !pc || G.Get(m, "Carrier") != null) continue;
                    var lp = frame.InverseTransformPoint(pc.transform.position);
                    if (pc.transform.root != frame.root && lp.magnitude > 40f) continue;
                    var aim = lp;
                    var r = pc.GetComponentInChildren<Renderer>();
                    if (r) aim = frame.InverseTransformPoint(r.bounds.center);
                    items.Add(Json.Obj("kind", "loose_missile", "chair", Key("Missile", lp), "module", "",
                        "full", true, "held", G.Name(pc), "held_type", m.GetType().Name,
                        "pos", RawJson.Vec(lp), "stand", null, "clicker", RawJson.Vec(aim)));
                }
            }
        }

        /// <summary>A module's power switch: on its mediator (same object or a child).</summary>
        static Component ModuleSwitch(Component module)
        {
            // Prefer the mediator of exactly this module: the helm has other modules'
            // switches (cruise control...) on the same console.
            foreach (var b in module.GetComponentsInChildren<MonoBehaviour>(true))
                if (b && ReferenceEquals(G.Get(b, "Module"), module) && G.Get(b, "PowerSwitch") is Component sw && sw) return sw;
            foreach (var b in module.GetComponentsInParent<MonoBehaviour>(true))
                if (b && ReferenceEquals(G.Get(b, "Module"), module) && G.Get(b, "PowerSwitch") is Component sw && sw) return sw;
            foreach (var b in module.GetComponentsInChildren<MonoBehaviour>(true))
                if (b && G.Get(b, "PowerSwitch") is Component sw && sw) return sw;
            foreach (var b in module.GetComponentsInParent<MonoBehaviour>(true))
                if (b && G.Get(b, "PowerSwitch") is Component sw && sw) return sw;
            return null;
        }

        static string Key(string name, Vector3 p) =>
            name + "@" + Mathf.RoundToInt(p.x) + "," + Mathf.RoundToInt(p.y) + "," + Mathf.RoundToInt(p.z);

        /// <summary>Ship: the void drive (power, switch, jump charge) and each engine's charge lever.</summary>
        static void AddVoidDrive(List<string> items, Transform frame)
        {
            var type = G.TypeByName("CG.Ship.Modules.VoidDriveModule");
            if (type == null) return;
            foreach (var m in FindObjectsOfType(type))
            {
                if (!(m is Component mc) || !mc || mc.transform.root != frame.root) continue;
                var p = frame.InverseTransformPoint(mc.transform.position);
                var sw = ModuleSwitch(mc);
                bool on = G.Get(G.Get(G.Get(m, "PowerDrain"), "IsOn"), "Value") is bool o && o;
                bool powered = G.Get(m, "IsPowered") is bool pw && pw;
                float charge = G.Get(m, "JumpCharge") is float c ? c : 0f;
                items.Add(Json.Obj("kind", "void_drive", "chair", Key("VoidDrive", p), "module", "",
                    "on", on, "powered", powered, "charge", charge,
                    "switch", sw ? RawJson.Vec(frame.InverseTransformPoint(sw.transform.position)) : null,
                    "pos", RawJson.Vec(p), "stand", null, "clicker", RawJson.Vec(p)));
                var engines = G.Get(m, "Engines") as Array;
                var states = G.Get(m, "EngineChargingStates") as bool[];
                if (engines == null) continue;
                for (int i = 0; i < engines.Length; i++)
                {
                    var lever = G.Get(engines.GetValue(i), "ChargeLever") as Component;
                    if (!lever) continue;
                    var lp = frame.InverseTransformPoint(lever.transform.position);
                    float leverPos = G.Get(lever, "LeverPosition") is float f ? f : 0f;
                    items.Add(Json.Obj("kind", "void_lever", "chair", Key("VoidLever", lp), "module", "",
                        "index", i, "charging", states != null && i < states.Length && states[i],
                        "lever_pos", leverPos, "pullable", G.Get(lever, "IsPullable") is bool pu && pu,
                        "pos", RawJson.Vec(lp), "stand", null, "clicker", RawJson.Vec(lp)));
                }
            }
        }

        /// <summary>Ship: each gravity scoop ("imu"): on/off and its power switch.</summary>
        static void AddGravityScoops(List<string> items, Transform frame)
        {
            var type = G.TypeByName("CG.Ship.Modules.GravityScoopModule");
            if (type == null) return;
            foreach (var m in FindObjectsOfType(type))
            {
                if (!(m is Component mc) || !mc || mc.transform.root != frame.root) continue;
                var p = frame.InverseTransformPoint(mc.transform.position);
                var sw = ModuleSwitch(mc);
                bool on = G.Get(G.Get(G.Get(m, "PowerDrain"), "IsOn"), "Value") is bool o && o;
                bool powered = G.Get(m, "IsPowered") is bool pw && pw;
                items.Add(Json.Obj("kind", "gravity_scoop", "chair", Key("GravityScoop", p), "module", G.Name(mc),
                    "on", on, "powered", powered,
                    "switch_name", sw ? G.Name(sw) : "",
                    "switch", sw ? RawJson.Vec(frame.InverseTransformPoint(sw.transform.position)) : null,
                    "pos", RawJson.Vec(p), "stand", null, "clicker", RawJson.Vec(p)));
            }
        }

        /// <summary>
        /// Ship: the helm (power, its switch, the void jump lever), the void jump state and
        /// how many of the crew sit in a chair or turret (for "valonnopeuteen").
        /// </summary>
        static void AddHelm(List<string> items, Transform frame, int occupied)
        {
            var type = G.TypeByName("CG.Ship.Modules.Helm");
            if (type == null) return;
            foreach (var m in FindObjectsOfType(type))
            {
                if (!(m is Component mc) || !mc || mc.transform.root != frame.root) continue;
                var p = frame.InverseTransformPoint(mc.transform.position);
                var sw = ModuleSwitch(mc);
                var lever = G.Get(m, "VoidJumpLever") as Component;
                bool on = G.Get(G.Get(G.Get(m, "PowerDrain"), "IsOn"), "Value") is bool o && o;
                bool powered = G.Get(m, "IsPowered") is bool pw && pw;
                var engineType = G.TypeByName("Gameplay.Ship.ShipEngine") ?? G.TypeByName("ShipEngine");
                var engine = engineType != null ? frame.root.GetComponentInChildren(engineType, true) : null;
                bool engineOn = G.Get(engine, "IsPowered") is bool ep && ep;
                bool engineSwitchedOn = G.Get(G.Get(G.Get(engine, "PowerDrain"), "IsOn"), "Value") is bool eo && eo;
                var engineSw = engine ? ModuleSwitch(engine) : null;
                var jumpType = G.TypeByName("Gameplay.Ship.VoidJump.VoidJumpSystem");
                var jump = jumpType != null ? frame.root.GetComponentInChildren(jumpType, true) : null;
                var state = G.Get(jump, "ActiveState");
                var room = G.Static("Photon.Pun.PhotonNetwork", "CurrentRoom");
                int players = G.Get(room, "PlayerCount") is byte pc ? pc : 1;
                items.Add(Json.Obj("kind", "helm", "chair", "Helm", "module", G.Name(mc),
                    "on", on, "powered", powered, "engine_powered", engineOn,
                    "jump_state", state != null ? state.GetType().Name : "",
                    "switch_name", sw ? G.Name(sw) : "", "lever_name", lever ? G.Name(lever) : "",
                    "engine_found", (bool)engine, "engine_on", engineSwitchedOn,
                    "engine_switch", engineSw ? RawJson.Vec(frame.InverseTransformPoint(engineSw.transform.position)) : null,
                    "engine_switch_name", engineSw ? G.Name(engineSw) : "",
                    "players", players, "seated_count", occupied,
                    "switch", sw ? RawJson.Vec(frame.InverseTransformPoint(sw.transform.position)) : null,
                    "lever", lever ? RawJson.Vec(frame.InverseTransformPoint(lever.transform.position)) : null,
                    "pos", RawJson.Vec(p), "stand", null, "clicker", RawJson.Vec(p)));
            }
        }

        /// <summary>Hub: the personal loadout terminals, as their screen's click target (world space).</summary>
        static void AddLoadoutTerminals(List<string> items)
        {
            var type = G.TypeByName("UI.PersonalLoadout.PersonalLoadoutTerminal");
            if (type == null) return;
            foreach (var o in FindObjectsOfType(type))
            {
                var clicker = G.Get(G.Get(o, "TerminalScreen"), "interactClicker") as Component;
                if (!clicker) continue;   // the logbook copy has no world screen
                var p = clicker.transform.position;
                items.Add(Json.Obj(
                    "kind", "terminal", "terminal_type", "personal_loadout",
                    "chair", "Terminal@" + Mathf.RoundToInt(p.x) + "," + Mathf.RoundToInt(p.y) + "," + Mathf.RoundToInt(p.z),
                    "chair_type", "PersonalLoadoutTerminal", "module", "", "module_type", "",
                    "pos", RawJson.Vec(p), "stand", null, "clicker", RawJson.Vec(p),
                    "facing", RawJson.Vec(clicker.transform.forward)));
            }
        }
    }
}
