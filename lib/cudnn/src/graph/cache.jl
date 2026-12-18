function cached_graph(build::Function, key::Tuple)
    # the plans belong to the handle: keep it alive, or reclaiming memory while building
    # (e.g. to allocate a workspace when autotuning) passes them on to another handle.
    h = handle()
    # Cache unsupported graphs to avoid repeated heuristic searches.
    cached = GC.@preserve h get!(h.plans, key) do
        try
            build()
        catch e
            e isa UnsupportedGraphError || rethrow()
            e
        end
    end
    cached isa UnsupportedGraphError && throw(cached)
    return cached::Graph
end

@public cached_graph
