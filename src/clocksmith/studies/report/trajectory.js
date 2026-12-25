// No network access or sample identifiers are required to browse the plot.
(() => {
    const data = JSON.parse(document.getElementById("profiles").textContent)
    const select = document.getElementById("gene")
    const plot = document.getElementById("plot")

    function draw(cohort, name, colour) {
        const box = document.createElement("section")
        box.style.cssText = "flex:1 1 320px;min-width:0"
        const heading = document.createElement("strong")
        heading.textContent = name
        box.append(heading)
        if (!Object.hasOwn(cohort.values, select.value)) {
            const note = document.createElement("p")
            note.textContent = "No unique matching gene ID"
            box.append(note)
            return box
        }
        const groups = new Map()
        cohort.ages.forEach((age, i) => {
            if (!groups.has(age)) groups.set(age, [])
            groups.get(age).push(cohort.values[select.value][i])
        })
        const ages = [...groups.keys()].sort((a, b) => a - b)
        const means = ages.map(age => {
            const values = groups.get(age)
            return values.reduce((x,y) => x + y, 0) / values.length
        })
        const values = cohort.values[select.value]
        const low = Math.max(0, values.reduce((x,y) => Math.min(x,y)) - .1)
        const high = values.reduce((x,y) => Math.max(x,y)) + .1
        const x = age => 47 + 275 * (age - ages[0]) / (ages.at(-1) - ages[0])
        const y = val => 155 - 130 * (val-low) / (high-low)
        const svg = document.createElementNS("http://www.w3.org/2000/svg","svg")
        svg.setAttribute("viewBox","0 0 348 208")
        svg.setAttribute("role","img")
        svg.setAttribute("aria-label", ages.map((t,i) => t+" "+data.units+", mean "+means[i].toFixed(3)).join(". "))
        function element(tag, attrs, text) {
            const node = document.createElementNS(svg.namespaceURI, tag)
            for (const [key,v] of Object.entries(attrs)) node.setAttribute(key, v)
            if (text !== undefined) node.textContent = text
            svg.append(node)
        }
        function label(px,py,text) {
            element("text", {x:px,y:py,"font-size":11,"text-anchor":"middle",fill:"#254342"},text)
        }
        for (const tick of [low,(low+high)/2,high]) {
            element("line",{x1:40,x2:335,y1:y(tick),y2:y(tick),stroke:"#e0e6df"})
            label(18,y(tick)+4,tick.toFixed(2))
        }
        let prev = -Infinity
        for (const age of ages) {
            const px = x(age)
            if (age === ages.at(-1) || (px-prev>=40 && 322-px>=40)) {
                label(px,176,Number(age.toPrecision(4)))
                prev = px
            }
            for(const value of groups.get(age)) {
                element("circle",{cx:px,cy:y(value),r:3.1,fill:colour,opacity:.57})
            }
        }
        label(184,199,"Age ("+data.units+")")
        element("polyline", {points:ages.map((t,i)=>x(t)+","+y(means[i])).join(" "),
            fill:"none",stroke:colour,"stroke-width":1.9})
        const delta = cohort.effects[select.value]
        const note = document.createElement("small")
        note.textContent = "Last minus first age " + (delta > 0 ? "+" : "") + delta.toFixed(3)
        box.append(svg, note)
        return box
    }
    function update() {
        plot.replaceChildren(draw(data.source,"Source","#007667"),draw(data.target,"Target","#485c94"))
    }
    select.addEventListener("change",update)
    update()
})()
