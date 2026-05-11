// =================================================================
// Front-end: maneja la carga de la red, el dibujo del DAG, las CPTs
// y la ejecución de consultas contra el backend Flask.
// =================================================================

let redActual = null;
let redIdActual = "cs50";

// ---------------------------------------------------------------- //
// Inicialización
// ---------------------------------------------------------------- //
document.addEventListener("DOMContentLoaded", () => {
    const select = document.getElementById("redSelect");
    redIdActual = select.value;
    select.addEventListener("change", (e) => {
        redIdActual = e.target.value;
        cargarRed(redIdActual);
    });

    document.getElementById("formConsulta").addEventListener("submit", onSubmit);

    document.getElementById("toggleTraza").addEventListener("click", () => {
        const traza = document.getElementById("traza");
        const btn = document.getElementById("toggleTraza");
        const oculta = traza.style.display === "none";
        traza.style.display = oculta ? "block" : "none";
        btn.textContent = oculta ? "Ocultar" : "Mostrar";
    });

    cargarRed(redIdActual);
});

// ---------------------------------------------------------------- //
// Carga de red desde el backend
// ---------------------------------------------------------------- //
async function cargarRed(id) {
    const r = await fetch(`/api/red/${id}`);
    const data = await r.json();
    if (data.error) {
        mostrarError(data.error);
        return;
    }
    redActual = data;
    dibujarDiagrama(data);
    dibujarCPTs(data);
    poblarFormulario(data);
    document.getElementById("resultadoCard").style.display = "none";
    document.getElementById("errorCard").style.display = "none";
}

// ---------------------------------------------------------------- //
// Diagrama SVG del DAG
// ---------------------------------------------------------------- //
function dibujarDiagrama(red) {
    const cont = document.getElementById("diagrama");
    const w = red.ancho_svg;
    const h = red.alto_svg;
    const nodoW = 150;
    const nodoH = 60;

    // Mapa por nombre para acceder rápido a coords.
    const map = {};
    red.nodos.forEach(n => map[n.nombre] = n);

    let svg = `<svg viewBox="0 0 ${w} ${h}" xmlns="http://www.w3.org/2000/svg" width="${w}" height="${h}">`;

    // Definición de marcador para flechas.
    svg += `<defs>
        <marker id="flecha" viewBox="0 0 10 10" refX="9" refY="5"
                markerWidth="8" markerHeight="8" orient="auto-start-reverse">
            <path d="M 0 0 L 10 5 L 0 10 z" fill="#475569"/>
        </marker>
    </defs>`;

    // Arcos primero (para que queden debajo de los nodos).
    red.arcos.forEach(a => {
        const p = map[a.padre];
        const h2 = map[a.hijo];
        // Punto de salida: borde inferior del padre; entrada: borde superior del hijo.
        const x1 = p.x;
        const y1 = p.y + nodoH / 2;
        const x2 = h2.x;
        const y2 = h2.y - nodoH / 2 - 4;
        // Curva Bezier suave
        const dy = (y2 - y1) / 2;
        const path = `M ${x1} ${y1} C ${x1} ${y1 + dy}, ${x2} ${y2 - dy}, ${x2} ${y2}`;
        svg += `<path class="bn-arc" d="${path}" />`;
    });

    // Nodos.
    red.nodos.forEach(n => {
        const x = n.x - nodoW / 2;
        const y = n.y - nodoH / 2;
        const cls = n.es_raiz ? "bn-node raiz" : "bn-node";
        const valoresStr = n.valores.join(", ");
        svg += `<g class="${cls}" data-nombre="${n.nombre}">
            <title>${n.nombre}\nValores: ${valoresStr}\nPadres: ${n.padres.join(", ") || "(ninguno)"}</title>
            <rect x="${x}" y="${y}" width="${nodoW}" height="${nodoH}" rx="10" ry="10"></rect>
            <text x="${n.x}" y="${n.y - 8}">${n.nombre}</text>
            <text class="valores" x="${n.x}" y="${n.y + 12}">{${valoresStr}}</text>
        </g>`;
    });

    svg += "</svg>";
    cont.innerHTML = svg;
}

// ---------------------------------------------------------------- //
// Tablas de Probabilidad Condicional
// ---------------------------------------------------------------- //
function dibujarCPTs(red) {
    const cont = document.getElementById("cpts");
    let html = "";
    red.cpts.forEach(cpt => {
        const titulo = cpt.padres.length
            ? `P(${cpt.nombre} | ${cpt.padres.join(", ")})`
            : `P(${cpt.nombre})`;

        let cabecera = "";
        cpt.padres.forEach(p => cabecera += `<th>${p}</th>`);
        cpt.valores.forEach(v => cabecera += `<th>${cpt.nombre}=${v}</th>`);

        let filas = "";
        cpt.filas.forEach(f => {
            let fila = "";
            f.padres.forEach(vp => fila += `<td class="padre">${vp}</td>`);
            cpt.valores.forEach(v => {
                const p = f.probs[v];
                const cls = p >= 0.5 ? "prob alta" : "prob";
                fila += `<td class="${cls}">${p.toFixed(4)}</td>`;
            });
            filas += `<tr>${fila}</tr>`;
        });

        html += `
            <div class="cpt">
                <div class="cpt-title">${titulo}</div>
                <table>
                    <thead><tr>${cabecera}</tr></thead>
                    <tbody>${filas}</tbody>
                </table>
            </div>`;
    });
    cont.innerHTML = html;
}

// ---------------------------------------------------------------- //
// Formulario: variable de consulta + dropdowns de evidencia
// ---------------------------------------------------------------- //
function poblarFormulario(red) {
    const sel = document.getElementById("variableConsulta");
    sel.innerHTML = "";
    red.nodos.forEach(n => {
        const opt = document.createElement("option");
        opt.value = n.nombre;
        opt.textContent = n.nombre;
        sel.appendChild(opt);
    });

    sel.addEventListener("change", () => construirEvidencia(red, sel.value));
    construirEvidencia(red, sel.value);
}

function construirEvidencia(red, variableConsulta) {
    const cont = document.getElementById("evidenciaContainer");
    cont.innerHTML = "";
    red.nodos.forEach(n => {
        if (n.nombre === variableConsulta) return;
        const div = document.createElement("div");
        div.className = "ev-item";
        const lbl = document.createElement("label");
        lbl.textContent = n.nombre;
        const sel = document.createElement("select");
        sel.dataset.nodo = n.nombre;
        const optVacia = document.createElement("option");
        optVacia.value = "";
        optVacia.textContent = "(no observado)";
        sel.appendChild(optVacia);
        n.valores.forEach(v => {
            const o = document.createElement("option");
            o.value = v;
            o.textContent = v;
            sel.appendChild(o);
        });
        div.appendChild(lbl);
        div.appendChild(sel);
        cont.appendChild(div);
    });
}

// ---------------------------------------------------------------- //
// Envío de la consulta
// ---------------------------------------------------------------- //
async function onSubmit(e) {
    e.preventDefault();
    const variable = document.getElementById("variableConsulta").value;
    const evidencia = {};
    document.querySelectorAll("#evidenciaContainer select").forEach(s => {
        if (s.value) evidencia[s.dataset.nodo] = s.value;
    });

    const r = await fetch("/api/consulta", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ red_id: redIdActual, variable, evidencia }),
    });
    const data = await r.json();
    if (data.error) {
        mostrarError(data.error);
        return;
    }
    document.getElementById("errorCard").style.display = "none";
    mostrarResultado(data);
    resaltarNodos(variable, evidencia);
}

// ---------------------------------------------------------------- //
// Resultado: distribución + traza
// ---------------------------------------------------------------- //
function mostrarResultado(data) {
    const card = document.getElementById("resultadoCard");
    card.style.display = "block";

    const evStr = Object.keys(data.evidencia).length
        ? Object.entries(data.evidencia).map(([k, v]) => `${k}=${v}`).join(", ")
        : "(sin evidencia)";
    document.getElementById("resumenConsulta").textContent =
        `P(${data.variable} | ${evStr})`;

    // Distribución como barras.
    const cont = document.getElementById("distribucion");
    cont.innerHTML = "";
    const max = Math.max(...Object.values(data.distribucion));
    Object.entries(data.distribucion).forEach(([v, p]) => {
        const pct = (p / max) * 100;
        cont.innerHTML += `
            <div class="dist-item">
                <div class="dist-label">${data.variable}=${v}</div>
                <div class="dist-bar"><div class="dist-bar-fill" style="width:${pct}%"></div></div>
                <div class="dist-value">${(p * 100).toFixed(2)}%</div>
            </div>`;
    });

    // Traza coloreada.
    const tz = document.getElementById("traza");
    tz.innerHTML = data.traza.map(ev => {
        let cls = "lt";
        const t = ev.texto;
        if (t.startsWith("===")) cls += " lt-titulo";
        else if (t.startsWith("Variable de consulta") ||
                 t.startsWith("Evidencia") ||
                 t.startsWith("Variables ocultas") ||
                 t.startsWith("Suma sin normalizar") ||
                 t.startsWith("Factor de normalización") ||
                 t.startsWith("Distribución posterior")) cls += " lt-seccion";
        else if (t.includes("(evidencia)")) cls += " lt-evidencia";
        else if (t.includes("oculta:")) cls += " lt-oculta";
        else if (t.startsWith("base:")) cls += " lt-base";
        else if (t.startsWith("->") || t.startsWith("Q(") ||
                 t.includes("contribución")) cls += " lt-resultado";

        const indent = "  ".repeat(ev.indent);
        return `<span class="${cls}">${indent}${escapeHtml(t)}</span>`;
    }).join("");
    tz.style.display = "block";
    document.getElementById("toggleTraza").textContent = "Ocultar";

    // Scroll a resultado
    card.scrollIntoView({ behavior: "smooth", block: "start" });
}

// ---------------------------------------------------------------- //
// Resalta los nodos del diagrama según la consulta y evidencia
// ---------------------------------------------------------------- //
function resaltarNodos(variable, evidencia) {
    document.querySelectorAll(".bn-node").forEach(g => {
        const nombre = g.dataset.nombre;
        g.classList.remove("evidencia", "consulta");
        if (nombre === variable) g.classList.add("consulta");
        else if (evidencia[nombre]) g.classList.add("evidencia");
    });
}

function mostrarError(msg) {
    document.getElementById("errorCard").style.display = "block";
    document.getElementById("errorMsg").textContent = msg;
}

function escapeHtml(s) {
    return s.replace(/[&<>"']/g, c => ({
        "&": "&amp;", "<": "&lt;", ">": "&gt;", "\"": "&quot;", "'": "&#39;"
    }[c]));
}
