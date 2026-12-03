! Copyright (C) 2021 Barcelona Supercomputing Center and University of
! Illinois at Urbana-Champaign
! SPDX-License-Identifier: MIT

!> \file
!> The camp_test_condensed_phase_diffusion program

!> Test of condensed_phase_diffusion reaction module
program camp_test_condensed_phase_diffusion

  use iso_c_binding

   use camp_util,                         only: i_kind, dp, assert, assert_msg, &
                                               almost_equal, string_t, warn_msg, &
                                               to_string, die_msg
  use camp_camp_core
  use camp_camp_state
  use camp_aero_rep_data
  use camp_aero_rep_factory
  use camp_aero_rep_single_particle
  use camp_aero_rep_modal_binned_mass
  use camp_solver_stats
  use camp_rxn_data
  use camp_rxn_condensed_phase_diffusion
  use camp_mechanism_data
#ifdef CAMP_USE_JSON
  use json_module
#endif
  use camp_mpi

  implicit none

  ! Number of timesteps to output in mechanisms
  integer(kind=i_kind) :: NUM_TIME_STEP = 100

  ! initialize mpi
  call camp_mpi_init()

  if (run_condensed_phase_diffusion_tests()) then
    if (camp_mpi_rank().eq.0) write(*,*) "Condensed-phase diffusion reaction tests - PASS"
  else
    if (camp_mpi_rank().eq.0) write(*,*) "Condensed-phase diffusion reaction tests - FAIL"
    stop 3
  end if

  ! finalize mpi
  call camp_mpi_finalize()

contains

!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!

  !> Run all camp_chem_mech_solver tests
  logical function run_condensed_phase_diffusion_tests() result(passed)

    use camp_camp_solver_data

    type(camp_solver_data_t), pointer :: camp_solver_data

    camp_solver_data => camp_solver_data_t()

    if (camp_solver_data%is_solver_available()) then
      passed = run_condensed_phase_diffusion_test(1)
      passed = passed .and. run_condensed_phase_diffusion_test(2)
    else
      call warn_msg(723042853, "No solver available")
      passed = .true.
    end if

    deallocate(camp_solver_data)

  end function run_condensed_phase_diffusion_tests

!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!

  !> Solve a mechanism consisting of a solute diffusing through the condensed phase
  !!
  !! Two scenarios are tested:
  !! (1) single-particle aerosol representation with 4 layers and 1 phase
  !! (2) single-particle aerosol representation with 2 particles, 2 layers,
  !!     and 2 phases per layer
  logical function run_condensed_phase_diffusion_test(scenario)

    use camp_constants

    !> Scenario flag
    integer, intent(in) :: scenario

    type(camp_core_t), pointer :: camp_core
    type(camp_state_t), pointer :: camp_state
    character(len=:), allocatable :: input_file_path, key, idx_prefix
    type(string_t), allocatable, dimension(:) :: output_file_path

    class(aero_rep_data_t), pointer :: aero_rep_ptr
    integer(kind=i_kind) :: num_state_var, state_size
    real(kind=dp), allocatable, dimension(:,:) :: model_conc, true_conc
    integer(kind=i_kind) :: idx_solute_l0, idx_solute_l1, idx_solute_l2, &
            idx_solute_l3, idx_H2O_l0, idx_H2O_l1, idx_H2O_l2, idx_H2O_l3, &
            i_time, i_spec, i
    integer(kind=i_kind) :: idx_org_l0, idx_org_l1, idx_solute_l0_org, idx_solute_l1_org
    integer(kind=i_kind) :: scenario2_state_ids(8,2), i_particle, i_pair
    integer(kind=i_kind) :: inner_state_id, outer_state_id
    real(kind=dp) :: time_step, time, conc_water, MW_solute, D_solute
    real(kind=dp) :: background_scale
    real(kind=dp) :: scenario2_k_inner(2,2), scenario2_k_outer(2,2)
    real(kind=dp) :: scenario2_initial_inner(2,2), scenario2_initial_outer(2,2)
    real(kind=dp) :: scenario2_equil_inner(2,2), scenario2_equil_outer(2,2)
    real(kind=dp) :: layer_volume_inner, layer_volume_outer
    real(kind=dp) :: phase_volume_inner, phase_volume_outer
    real(kind=dp) :: radius_inner, radius_outer, interface_area, total_layer_thickness
    real(kind=dp) :: decay_rate, decay_factor, concentration_sum
#ifdef CAMP_USE_MPI
    character, allocatable :: buffer(:), buffer_copy(:)
    integer(kind=i_kind) :: pack_size, pos, i_elem, results, rank_1_results
#endif

    type(solver_stats_t), target :: solver_stats
    real(kind=dp), target :: radius, number_conc
    real(kind=dp) :: layer_thickness_l0, layer_thickness_l1, layer_thickness_l2, layer_thickness_l3
    real(kind=dp) :: surface_area_l0, surface_area_l1, surface_area_l2
    real(kind=dp) :: volume_phase_l1_p1, volume_phase_l2_p1
    real(kind=dp) :: rate_outer, expected_rate_inner, expected_rate_outer
    real(kind=dp) :: test_tolerance
    real(kind=dp) :: volume_phase_l3, volume_phase_l2
    real(kind=dp) :: volume_phase_l1, volume_phase_l0

    integer(kind=i_kind) :: i_sect_unused, i_sect_the_mode

    ! For setting particle radius and number concentration
    type(aero_rep_factory_t) :: aero_rep_factory
    type(aero_rep_update_data_single_particle_number_t) :: number_update

    ! Variables for diffusion coefficient testing
    type(mechanism_data_t), pointer :: mechanism
    class(rxn_data_t), pointer :: rxn
    integer(kind=i_kind) :: i_rxn, num_adjacent_pairs, total_jac_elem, max_jac_elem, pair_jac_elem
    real(kind=dp) :: diff_coeff_expected
    integer(kind=i_kind) :: num_int_prop
    real(kind=dp), allocatable :: diff_coeff_inner(:), diff_coeff_outer(:)
    real(kind=dp), allocatable :: phase_id_inner(:), phase_id_outer(:)
    real(kind=dp), allocatable :: aero_spec_inner(:), aero_spec_outer(:)
    real(kind=dp), allocatable :: phase_id_inner_expected(:), phase_id_outer_expected(:)
    real(kind=dp), allocatable :: aero_spec_inner_expected(:), aero_spec_outer_expected(:)
    real(kind=dp), allocatable :: diff_coeff_inner_expected(:), diff_coeff_outer_expected(:)
    real(kind=dp) :: rate_inner

    call assert_msg(227053212, scenario.ge.1 .and. scenario.le.2, &
              "Invalid scenario specified: "//to_string( scenario ))

    run_condensed_phase_diffusion_test = .true.

    ! Allocate space for the results
    if (scenario.eq.1) then
      num_state_var = 52
    else if (scenario.eq.2) then
      num_state_var = 16
    end if
    allocate(model_conc(0:NUM_TIME_STEP, num_state_var))
    allocate(true_conc(0:NUM_TIME_STEP, num_state_var))

    ! Set the rate constants (for calculating the true values)
    MW_solute = 0.058 ! molecular weight of solute (kg/mol)
    D_solute = 1.5e-10 ! diffusion coeff of solute in condensed phase (m2/s)
    conc_water = 2.3d-2 ! molar concentration of water in the condensed phase (mol/m3)
    !!! JJJ: Where is the size of the particle specified???

    ! Set output time step (s)
    time_step = 1.0
    background_scale = 1.0
    if (scenario.eq.2) then
      ! Large fixed backgrounds make the changing solute a small perturbation
      ! to the geometry while keeping the frozen-geometry exchange measurable.
      background_scale = 1.0d5
      time_step = 1.0d4
    end if

#ifdef CAMP_USE_MPI
    ! Load the model data on root process and pass it to process 1 for solving
    if (camp_mpi_rank().eq.0) then
#endif

      ! Get the condensed_phase_diffusion reaction mechanism json file
      if (scenario.eq.1) then
        input_file_path = 'test_condensed_phase_diffusion_config.json'
      else if (scenario.eq.2) then
        input_file_path = 'test_condensed_phase_diffusion_config_2.json'
      end if

      ! Construct a camp_core variable
      camp_core => camp_core_t(input_file_path)

      deallocate(input_file_path)

      ! Initialize the model
      call camp_core%initialize()

      ! Find the aerosol representation
      key = "my aero rep 2"
      call assert(337943171, camp_core%get_aero_rep(key, aero_rep_ptr))

      select type (aero_rep_ptr)
        type is (aero_rep_single_particle_t)
          call camp_core%initialize_update_object( aero_rep_ptr, &
                                                     number_update )
        class default
          call die_msg(594380626, "Incorrect aerosol representation type")
      end select

      ! Get species indices
      if (scenario.eq.1) then
        idx_prefix = "P1.zero layer."
        key = idx_prefix//"aqueous aerosol.solute_aq"
        idx_solute_l0 = aero_rep_ptr%spec_state_id(key);

        key = idx_prefix//"aqueous aerosol.H2O_aq"
        idx_H2O_l0 = aero_rep_ptr%spec_state_id(key);

        idx_prefix = "P1.one layer."
        key = idx_prefix//"aqueous aerosol.solute_aq"
        idx_solute_l1 = aero_rep_ptr%spec_state_id(key);

        key = idx_prefix//"aqueous aerosol.H2O_aq"
        idx_H2O_l1 = aero_rep_ptr%spec_state_id(key);

        idx_prefix = "P1.two layer."
        key = idx_prefix//"aqueous aerosol.solute_aq"
        idx_solute_l2 = aero_rep_ptr%spec_state_id(key);

        key = idx_prefix//"aqueous aerosol.H2O_aq"
        idx_H2O_l2 = aero_rep_ptr%spec_state_id(key);

        idx_prefix = "P1.three layer."
        key = idx_prefix//"aqueous aerosol.solute_aq"
        idx_solute_l3 = aero_rep_ptr%spec_state_id(key);

        key = idx_prefix//"aqueous aerosol.H2O_aq"
        idx_H2O_l3 = aero_rep_ptr%spec_state_id(key);

        ! Make sure the expected species are in the model
        call assert(050889938, idx_solute_l0.gt.0)
        call assert(599205790, idx_solute_l1.gt.0)
        call assert(434244152, idx_solute_l2.gt.0)
        call assert(260481458, idx_solute_l3.gt.0)
        call assert(149096792, idx_H2O_l0.gt.0)
        call assert(011666208, idx_H2O_l1.gt.0)
        call assert(465533442, idx_H2O_l2.gt.0)
        call assert(250659956, idx_H2O_l3.gt.0)
      else if (scenario.eq.2) then
        idx_prefix = "P1.inner layer."
        key = idx_prefix//"aqueous aerosol.solute_aq"
        idx_solute_l0 = aero_rep_ptr%spec_state_id(key)
        key = idx_prefix//"aqueous aerosol.H2O_aq"
        idx_H2O_l0 = aero_rep_ptr%spec_state_id(key)
        key = idx_prefix//"organic aerosol.organic_sp"
        idx_org_l0 = aero_rep_ptr%spec_state_id(key)
        key = idx_prefix//"organic aerosol.solute_aq"
        idx_solute_l0_org = aero_rep_ptr%spec_state_id(key)

        idx_prefix = "P1.outer layer."
        key = idx_prefix//"aqueous aerosol.solute_aq"
        idx_solute_l1 = aero_rep_ptr%spec_state_id(key)
        key = idx_prefix//"aqueous aerosol.H2O_aq"
        idx_H2O_l1 = aero_rep_ptr%spec_state_id(key)
        key = idx_prefix//"organic aerosol.organic_sp"
        idx_org_l1 = aero_rep_ptr%spec_state_id(key)
        key = idx_prefix//"organic aerosol.solute_aq"
        idx_solute_l1_org = aero_rep_ptr%spec_state_id(key)

        call assert(670125843, idx_solute_l0.gt.0)
        call assert(641723066, idx_H2O_l0.gt.0)
        call assert(102439885, idx_org_l0.gt.0)
        call assert(309792114, idx_solute_l0_org.gt.0)
        call assert(943449331, idx_solute_l1.gt.0)
        call assert(970000987, idx_H2O_l1.gt.0)
        call assert(192837465, idx_org_l1.gt.0)
        call assert(679424709, idx_solute_l1_org.gt.0)

        scenario2_state_ids(:,1) = (/idx_solute_l0, idx_H2O_l0, idx_org_l0, &
                                     idx_solute_l0_org, idx_solute_l1, &
                                     idx_H2O_l1, idx_org_l1, idx_solute_l1_org/)

        idx_prefix = "P2.inner layer."
        key = idx_prefix//"aqueous aerosol.solute_aq"
        scenario2_state_ids(1,2) = aero_rep_ptr%spec_state_id(key)
        key = idx_prefix//"aqueous aerosol.H2O_aq"
        scenario2_state_ids(2,2) = aero_rep_ptr%spec_state_id(key)
        key = idx_prefix//"organic aerosol.organic_sp"
        scenario2_state_ids(3,2) = aero_rep_ptr%spec_state_id(key)
        key = idx_prefix//"organic aerosol.solute_aq"
        scenario2_state_ids(4,2) = aero_rep_ptr%spec_state_id(key)

        idx_prefix = "P2.outer layer."
        key = idx_prefix//"aqueous aerosol.solute_aq"
        scenario2_state_ids(5,2) = aero_rep_ptr%spec_state_id(key)
        key = idx_prefix//"aqueous aerosol.H2O_aq"
        scenario2_state_ids(6,2) = aero_rep_ptr%spec_state_id(key)
        key = idx_prefix//"organic aerosol.organic_sp"
        scenario2_state_ids(7,2) = aero_rep_ptr%spec_state_id(key)
        key = idx_prefix//"organic aerosol.solute_aq"
        scenario2_state_ids(8,2) = aero_rep_ptr%spec_state_id(key)
      end if

#ifdef CAMP_USE_MPI
      ! pack the camp core
      pack_size = camp_core%pack_size()
      pack_size = pack_size &
                + number_update%pack_size()
      allocate(buffer(pack_size))
      pos = 0
      call camp_core%bin_pack(buffer, pos)
      call number_update%bin_pack(buffer, pos)
      call assert(761722462, pos.eq.pack_size)
    end if

    ! broadcast the species ids
    if (scenario.eq.1) then
      call camp_mpi_bcast_integer(idx_solute_l0)
      call camp_mpi_bcast_integer(idx_solute_l1)
      call camp_mpi_bcast_integer(idx_solute_l2)
      call camp_mpi_bcast_integer(idx_solute_l3)
      call camp_mpi_bcast_integer(idx_H2O_l0)
      call camp_mpi_bcast_integer(idx_H2O_l1)
      call camp_mpi_bcast_integer(idx_H2O_l2)
      call camp_mpi_bcast_integer(idx_H2O_l3)
    else if (scenario.eq.2) then
      call camp_mpi_bcast_integer(idx_solute_l0)
      call camp_mpi_bcast_integer(idx_H2O_l0)
      call camp_mpi_bcast_integer(idx_org_l0)
      call camp_mpi_bcast_integer(idx_solute_l0_org)
      call camp_mpi_bcast_integer(idx_solute_l1)
      call camp_mpi_bcast_integer(idx_H2O_l1)
      call camp_mpi_bcast_integer(idx_org_l1)
      call camp_mpi_bcast_integer(idx_solute_l1_org)
      do i_particle = 1, 2
        do i = 1, 8
          call camp_mpi_bcast_integer(scenario2_state_ids(i,i_particle))
        end do
      end do
    end if

    ! broadcast the buffer size
    call camp_mpi_bcast_integer(pack_size)

    if (camp_mpi_rank().eq.1) then
      ! allocate the buffer to receive data
      allocate(buffer(pack_size))
    end if

    ! broadcast the data
    call camp_mpi_bcast_packed(buffer)

    if (camp_mpi_rank().eq.1) then
      ! unpack the data
      camp_core => camp_core_t()
      pos = 0
      call camp_core%bin_unpack(buffer, pos)
      call number_update%bin_unpack(buffer, pos)
      call assert(967359696, pos.eq.pack_size)
      allocate(buffer_copy(pack_size))
      pos = 0
      call camp_core%bin_pack(buffer_copy, pos)
      call number_update%bin_pack(buffer_copy, pos)
      call assert(524365939, pos.eq.pack_size)
      do i_elem = 1, pack_size
        call assert_msg(811596732, buffer(i_elem).eq.buffer_copy(i_elem), &
                "Mismatch in element :"//trim(to_string(i_elem)))
      end do

      ! solve and evaluate results on process 1
#endif

      ! Initialize the solver
      call camp_core%solver_initialize()

      ! Get a model state variable
      camp_state => camp_core%new_state()

      ! Check the size of the state array
      state_size = size(camp_state%state_var)
      call assert_msg(093459490, state_size.eq.NUM_STATE_VAR, &
                      "Wrong state size: "//to_string( state_size ))

      ! Save the initial concentrations
      true_conc(:,:) = 0.0
      if (scenario.eq.1) then
        true_conc(0,idx_solute_l0) = 0.0
        true_conc(0,idx_solute_l1) = 0.0
        true_conc(0,idx_solute_l2) = 0.0
        true_conc(0,idx_solute_l3) = 1.0d-2
        true_conc(:,idx_H2O_l0) = conc_water
        true_conc(:,idx_H2O_l1) = conc_water
        true_conc(:,idx_H2O_l2) = conc_water
        true_conc(:,idx_H2O_l3) = conc_water
      else if (scenario.eq.2) then
        do i_particle = 1, 2
          true_conc(0,scenario2_state_ids(1,i_particle)) = 0.0
          true_conc(0,scenario2_state_ids(2,i_particle)) = conc_water * background_scale
          true_conc(0,scenario2_state_ids(3,i_particle)) = 2.0d-2 * background_scale
          true_conc(0,scenario2_state_ids(4,i_particle)) = 0.0
          true_conc(0,scenario2_state_ids(5,i_particle)) = 1.0d-2
          true_conc(0,scenario2_state_ids(6,i_particle)) = conc_water * background_scale
          true_conc(0,scenario2_state_ids(7,i_particle)) = 2.0d-2 * background_scale
          true_conc(0,scenario2_state_ids(8,i_particle)) = 1.0d-2
        end do
      end if
      if (scenario.eq.1) then
        number_conc = 1.3e6         ! particle number concentration (#/cc)
      else if (scenario.eq.2) then
        ! fewer, larger particles give thicker layers and a smaller
        ! surface-area-to-volume ratio, which reduces diffusion rate constants
        ! that were making the ODE system stiff
        number_conc = 1.3e6         ! particle number concentration (#/cc)
      end if
      true_conc(0,:) = true_conc(0,:) / (number_conc * 1000.0) ! convert to kg/m3 per particle
      model_conc(0,:) = true_conc(0,:)

      ! single particle aerosol mass concentrations are per particle
      ! radius (m) calculated based on particle mass

      if (scenario.eq.1) then
        radius = ( ( true_conc(0,idx_solute_l0) +  &
                     true_conc(0,idx_solute_l1) +  &
                      true_conc(0,idx_solute_l2) +  &
                     true_conc(0,idx_solute_l3) + &
                     true_conc(0,idx_H2O_l0) + & 
                     true_conc(0,idx_H2O_l1) + & 
                     true_conc(0,idx_H2O_l2) + & 
                     true_conc(0,idx_H2O_l3) ) &
                     * 3.0 / 4.0 / 3.14159265359 )**(1.0/3.0)
        layer_thickness_l3 = ( ( true_conc(0,idx_solute_l0) +  &
                     true_conc(0,idx_solute_l1) +  &
                     true_conc(0,idx_solute_l2) +  &
                     true_conc(0,idx_solute_l3) + &
                     true_conc(0,idx_H2O_l0) + & 
                     true_conc(0,idx_H2O_l1) + & 
                     true_conc(0,idx_H2O_l2) + & 
                     true_conc(0,idx_H2O_l3) ) &
                     * 3.0 / 4.0 / 3.14159265359 )**(1.0/3.0) - &
                     ( ( true_conc(0,idx_solute_l0) +  &
                     true_conc(0,idx_solute_l1) +  &
                     true_conc(0,idx_solute_l2) + &
                     true_conc(0,idx_H2O_l0) + & 
                     true_conc(0,idx_H2O_l1) + & 
                     true_conc(0,idx_H2O_l2) ) &
                     * 3.0 / 4.0 / 3.14159265359 )**(1.0/3.0)
          layer_thickness_l2 = ( ( true_conc(0,idx_solute_l0) +  &
                     true_conc(0,idx_solute_l1) +  &
                     true_conc(0,idx_solute_l2) + &
                     true_conc(0,idx_H2O_l0) + & 
                     true_conc(0,idx_H2O_l1) + & 
                     true_conc(0,idx_H2O_l2) ) &
                     * 3.0 / 4.0 / 3.14159265359 )**(1.0/3.0) - &
                     ( ( true_conc(0,idx_solute_l0) +  &
                     true_conc(0,idx_solute_l1) + &
                     true_conc(0,idx_H2O_l0) + & 
                     true_conc(0,idx_H2O_l1) ) &
                     * 3.0 / 4.0 / 3.14159265359 )**(1.0/3.0)
          layer_thickness_l1 = ( ( true_conc(0,idx_solute_l0) +  &
                     true_conc(0,idx_solute_l1) + &
                     true_conc(0,idx_H2O_l0) + & 
                     true_conc(0,idx_H2O_l1) ) &
                     * 3.0 / 4.0 / 3.14159265359 )**(1.0/3.0) - &
                     ( (true_conc(0,idx_solute_l0) + &
                     true_conc(0,idx_H2O_l0) ) &
                     * 3.0 / 4.0 / 3.14159265359 )**(1.0/3.0)
          layer_thickness_l0 = ( ( true_conc(0,idx_solute_l0) +  &
                     true_conc(0,idx_H2O_l0) ) &
                     * 3.0 / 4.0 / 3.14159265359 )**(1.0/3.0)
          surface_area_l2 = 4.0 * 3.14159265359 * ( ( true_conc(0,idx_solute_l0) +  &
                     true_conc(0,idx_solute_l1) +  &
                     true_conc(0,idx_solute_l2) + &
                     true_conc(0,idx_H2O_l0) + & 
                     true_conc(0,idx_H2O_l1) + & 
                     true_conc(0,idx_H2O_l2) ) &
                     * 3.0 / 4.0 / 3.14159265359 )**(2.0/3.0)
          surface_area_l1 = 4.0 * 3.14159265359 * ( ( true_conc(0,idx_solute_l0) +  &
                     true_conc(0,idx_solute_l1) + &
                     true_conc(0,idx_H2O_l0) + & 
                     true_conc(0,idx_H2O_l1) ) &
                     * 3.0 / 4.0 / 3.14159265359 )**(2.0/3.0)
          surface_area_l0 = 4.0 * 3.14159265359 * ( ( true_conc(0,idx_solute_l0) +  &
                     true_conc(0,idx_H2O_l0) ) &
                     * 3.0 / 4.0 / 3.14159265359 )**(2.0/3.0)
      else if (scenario.eq.2) then
        do i_particle = 1, 2
          layer_volume_inner = sum(true_conc(0,scenario2_state_ids(1:4,i_particle)))
          layer_volume_outer = sum(true_conc(0,scenario2_state_ids(5:8,i_particle)))
          radius_inner = (layer_volume_inner * 3.0 / 4.0 / 3.14159265359)**(1.0/3.0)
          radius_outer = ((layer_volume_inner + layer_volume_outer) * &
                          3.0 / 4.0 / 3.14159265359)**(1.0/3.0)
          total_layer_thickness = radius_outer

          do i_pair = 1, 2
            if (i_pair.eq.1) then
              inner_state_id = scenario2_state_ids(1,i_particle)
              outer_state_id = scenario2_state_ids(8,i_particle)
              phase_volume_inner = sum(true_conc(0,scenario2_state_ids(1:2,i_particle)))
              phase_volume_outer = sum(true_conc(0,scenario2_state_ids(7:8,i_particle)))
              interface_area = (phase_volume_inner / layer_volume_inner) * &
                               (phase_volume_outer / layer_volume_outer) * &
                               4.0 * 3.14159265359 * radius_inner**2
              scenario2_k_inner(i_pair,i_particle) = &
                  2.0 * interface_area / phase_volume_inner * (1.5d-9 / total_layer_thickness)
              scenario2_k_outer(i_pair,i_particle) = &
                  2.0 * interface_area / phase_volume_outer * (1.5d-10 / total_layer_thickness)
            else
              inner_state_id = scenario2_state_ids(4,i_particle)
              outer_state_id = scenario2_state_ids(5,i_particle)
              phase_volume_inner = sum(true_conc(0,scenario2_state_ids(3:4,i_particle)))
              phase_volume_outer = sum(true_conc(0,scenario2_state_ids(5:6,i_particle)))
              interface_area = (phase_volume_inner / layer_volume_inner) * &
                               (phase_volume_outer / layer_volume_outer) * &
                               4.0 * 3.14159265359 * radius_inner**2
              scenario2_k_inner(i_pair,i_particle) = &
                  2.0 * interface_area / phase_volume_inner * (1.5d-10 / total_layer_thickness)
              scenario2_k_outer(i_pair,i_particle) = &
                  2.0 * interface_area / phase_volume_outer * (1.5d-9 / total_layer_thickness)
            end if

            scenario2_initial_inner(i_pair,i_particle) = true_conc(0,inner_state_id)
            scenario2_initial_outer(i_pair,i_particle) = true_conc(0,outer_state_id)
            concentration_sum = scenario2_initial_inner(i_pair,i_particle) + &
                                scenario2_initial_outer(i_pair,i_particle)
            decay_rate = scenario2_k_inner(i_pair,i_particle) + scenario2_k_outer(i_pair,i_particle)
            scenario2_equil_inner(i_pair,i_particle) = &
                concentration_sum * scenario2_k_outer(i_pair,i_particle) / decay_rate
            scenario2_equil_outer(i_pair,i_particle) = &
                concentration_sum * scenario2_k_inner(i_pair,i_particle) / decay_rate
          end do
        end do
        test_tolerance = 2.0d-2
      end if

      ! Update the aerosol representation (single particle only)
      call number_update%set_number__n_m3(1, number_conc)
      call camp_core%update_data(number_update)

      ! Set the initial state in the model
      camp_state%state_var(:) = model_conc(0,:)

#ifdef CAMP_DEBUG
      ! Evaluate the Jacobian during solving
      solver_stats%eval_Jac = .true.
#endif

      ! Integrate the mechanism
      do i_time = 1, NUM_TIME_STEP

        ! Get the modeled conc
        call camp_core%solve(camp_state, time_step, &
                              solver_stats = solver_stats)
        model_conc(i_time,:) = camp_state%state_var(:)
        if (camp_mpi_rank().eq.0) then
          write(*,*) "Solver statistics for scenario ", scenario, &
                     ", time step ", i_time
          call solver_stats%print()
        end if

#ifdef CAMP_DEBUG
        ! Check the Jacobian evaluations
        call assert_msg(932294096, solver_stats%Jac_eval_fails.eq.0, &
                        trim( to_string( solver_stats%Jac_eval_fails ) )// &
                        " Jacobian evaluation failures at time step "// &
                        trim( to_string( i_time ) ) )
#endif

        if (scenario.eq.2) then
          do i_particle = 1, 2
            true_conc(i_time,scenario2_state_ids(2,i_particle)) = &
                true_conc(0,scenario2_state_ids(2,i_particle))
            true_conc(i_time,scenario2_state_ids(3,i_particle)) = &
                true_conc(0,scenario2_state_ids(3,i_particle))
            true_conc(i_time,scenario2_state_ids(6,i_particle)) = &
                true_conc(0,scenario2_state_ids(6,i_particle))
            true_conc(i_time,scenario2_state_ids(7,i_particle)) = &
                true_conc(0,scenario2_state_ids(7,i_particle))
            do i_pair = 1, 2
              if (i_pair.eq.1) then
                inner_state_id = scenario2_state_ids(1,i_particle)
                outer_state_id = scenario2_state_ids(8,i_particle)
              else
                inner_state_id = scenario2_state_ids(4,i_particle)
                outer_state_id = scenario2_state_ids(5,i_particle)
              end if
                  decay_rate = scenario2_k_inner(i_pair,i_particle) + &
                      scenario2_k_outer(i_pair,i_particle)
                  decay_factor = exp(-i_time * time_step * decay_rate)
              true_conc(i_time,inner_state_id) = scenario2_equil_inner(i_pair,i_particle) + &
                  (scenario2_initial_inner(i_pair,i_particle) - &
                    scenario2_equil_inner(i_pair,i_particle)) * decay_factor
              true_conc(i_time,outer_state_id) = scenario2_equil_outer(i_pair,i_particle) + &
                  (scenario2_initial_outer(i_pair,i_particle) - &
                    scenario2_equil_outer(i_pair,i_particle)) * decay_factor
              call assert_msg(730184621, &
                  almost_equal(model_conc(i_time,inner_state_id), &
                               true_conc(i_time,inner_state_id), test_tolerance, 1.0d-24), &
                  "Scenario 2 inner analytic mismatch at t="//trim(to_string(i_time*time_step))// &
                    " particle "//trim(to_string(i_particle))//" pair "//trim(to_string(i_pair))// &
                    ": model="//trim(to_string(model_conc(i_time,inner_state_id)))// &
                    " analytic="//trim(to_string(true_conc(i_time,inner_state_id))))
              call assert_msg(678744896, &
                  almost_equal(model_conc(i_time,outer_state_id), &
                               true_conc(i_time,outer_state_id), test_tolerance, 1.0d-24), &
                  "Scenario 2 outer analytic mismatch at t="//trim(to_string(i_time*time_step))// &
                    " particle "//trim(to_string(i_particle))//" pair "//trim(to_string(i_pair))// &
                    ": model="//trim(to_string(model_conc(i_time,outer_state_id)))// &
                    " analytic="//trim(to_string(true_conc(i_time,outer_state_id))))
            end do
          end do
        end if

      end do

      ! Save the model results
      if (scenario.eq.1) then
        open(unit=9, file="out/condensed_phase_diffusion_results.txt", &
             status="replace", action="write")
      else if (scenario.eq.2) then
        open(unit=7, file="out/condensed_phase_diffusion_results_2.txt", &
             status="replace", action="write")
      end if
      do i_time = 0, NUM_TIME_STEP
        if (scenario.eq.1) then
          write(9,*) i_time*time_step, &
               ' ', model_conc(i_time, idx_solute_l0), &
               ' ', model_conc(i_time, idx_solute_l1), &
               ' ', model_conc(i_time, idx_solute_l2), &
               ' ', model_conc(i_time, idx_solute_l3), &
               ' ', model_conc(i_time, idx_H2O_l0), &
               ' ', model_conc(i_time, idx_H2O_l1), &
               ' ', model_conc(i_time, idx_H2O_l2), &
               ' ', model_conc(i_time, idx_H2O_l3), &
               ' ', true_conc(i_time, idx_solute_l0), &
               ' ', true_conc(i_time, idx_solute_l1), &
               ' ', true_conc(i_time, idx_solute_l2), &
               ' ', true_conc(i_time, idx_solute_l3), &
               ' ', true_conc(i_time, idx_H2O_l0), &
               ' ', true_conc(i_time, idx_H2O_l1), &
               ' ', true_conc(i_time, idx_H2O_l2), &
               ' ', true_conc(i_time, idx_H2O_l3)
        else if (scenario.eq.2) then
          write(7,*) i_time*time_step, &
               ' ', model_conc(i_time, idx_solute_l0), &
               ' ', model_conc(i_time, idx_H2O_l0), &
               ' ', model_conc(i_time, idx_org_l0), &
               ' ', model_conc(i_time, idx_solute_l0_org), &
               ' ', model_conc(i_time, idx_solute_l1), &
               ' ', model_conc(i_time, idx_H2O_l1), &
               ' ', model_conc(i_time, idx_org_l1), &
               ' ', model_conc(i_time, idx_solute_l1_org), &
               ' ', true_conc(i_time, inner_state_id), &
               ' ', true_conc(i_time, outer_state_id)
        end if
      end do
      if (scenario.eq.1) then
        close(9)
      else if (scenario.eq.2) then
        close(7)
      end if

      ! Test diffusion coefficients
      key = "condensed phase diffusion"
      if (camp_core%get_mechanism(key, mechanism)) then
        ! Find the condensed phase diffusion reaction
        do i_rxn = 1, mechanism%size()
          rxn => mechanism%get_rxn(i_rxn)
          select type (rxn_diffusion => rxn)
            class is (rxn_condensed_phase_diffusion_t)
              ! Get the number of adjacent phase pairs
              num_adjacent_pairs = rxn_diffusion%condensed_data_int(1)
              total_jac_elem = 0
              max_jac_elem = 0
              do i = 1, num_adjacent_pairs
                pair_jac_elem = rxn_diffusion%condensed_data_int(2 + 2*num_adjacent_pairs + i) + &
                                rxn_diffusion%condensed_data_int(2 + 3*num_adjacent_pairs + i)
                total_jac_elem = total_jac_elem + pair_jac_elem
                max_jac_elem = max(max_jac_elem, pair_jac_elem)
              end do
              call assert_msg(245911801, size(rxn_diffusion%condensed_data_int) .eq. &
                              2 + 14*num_adjacent_pairs + total_jac_elem, &
                              "Unexpected condensed integer data size.")
              call assert_msg(245911802, rxn_diffusion%condensed_data_int(2) .eq. max_jac_elem, &
                              "Unexpected maximum Jacobian element count.")
              call assert_msg(245911803, size(rxn_diffusion%condensed_data_real) .eq. &
                              2*num_adjacent_pairs + 25*max_jac_elem, &
                              "Unexpected condensed real data size.")

              ! Allocate arrays for diffusion coefficients
              if (.not. allocated(diff_coeff_inner)) then
                allocate(diff_coeff_inner(num_adjacent_pairs))
                allocate(diff_coeff_outer(num_adjacent_pairs))
              end if
              if (.not. allocated(phase_id_inner)) then
                allocate(phase_id_inner(num_adjacent_pairs))
                allocate(phase_id_inner_expected(num_adjacent_pairs))
                allocate(phase_id_outer(num_adjacent_pairs))
                allocate(phase_id_outer_expected(num_adjacent_pairs))
              end if
              if (.not. allocated(aero_spec_inner)) then
                allocate(aero_spec_inner(num_adjacent_pairs))
                allocate(aero_spec_inner_expected(num_adjacent_pairs))
                allocate(aero_spec_outer(num_adjacent_pairs))
                allocate(aero_spec_outer_expected(num_adjacent_pairs))
              end if
              
              ! Extract diffusion coefficients from condensed data
              num_int_prop = 2
              do i = 1, num_adjacent_pairs
                diff_coeff_inner(i) = rxn_diffusion%condensed_data_real(i)
                diff_coeff_outer(i) = rxn_diffusion%condensed_data_real(num_adjacent_pairs + i)
                phase_id_inner(i) = rxn_diffusion%condensed_data_int(i + num_int_prop)
                phase_id_outer(i) = rxn_diffusion%condensed_data_int(num_adjacent_pairs + i + num_int_prop)
                aero_spec_inner(i) = rxn_diffusion%condensed_data_int((5 * num_adjacent_pairs) + i + num_int_prop)
                aero_spec_outer(i) = rxn_diffusion%condensed_data_int((6 * num_adjacent_pairs) + i + num_int_prop)
              end do
              
              ! Test that all diffusion coefficients match the expected value
              diff_coeff_expected = 1.5d-10
              if (scenario.eq.1) then
                call assert_msg(065137454, num_adjacent_pairs.eq.17, &
                                "Unexpected adjacent phase pair count: "//trim(to_string(num_adjacent_pairs)))
                phase_id_inner_expected = (/1,3,5,1,2,3,5,6,7,9,10,11,13,14,15,1,3/)
                phase_id_outer_expected = (/2,4,6,2,3,4,6,7,8,10,11,12,14,15,16,2,4/)
                aero_spec_inner_expected = (/1,5,9,13,15,17,21,23,25,29,31,33,37,39,41,45,49/)
                aero_spec_outer_expected = (/3,7,11,15,17,19,23,25,27,31,33,35,39,41,43,47,51/)
                do i = 1, num_adjacent_pairs
                  call assert_msg(449021345, almost_equal(diff_coeff_inner(i), diff_coeff_expected, 1.0d-15), &
                                  "DIFF_COEFF_INNER_ for pair "//trim(to_string(i))//" is "// &
                                  trim(to_string(diff_coeff_inner(i)))//" expected "// &
                                  trim(to_string(diff_coeff_expected)))
                  call assert_msg(593847156, almost_equal(diff_coeff_outer(i), diff_coeff_expected, 1.0d-15), &
                                  "DIFF_COEFF_OUTER_ for pair "//trim(to_string(i))//" is "// &
                                  trim(to_string(diff_coeff_outer(i)))//" expected "// &
                                  trim(to_string(diff_coeff_expected)))
                  call assert_msg(678901234, phase_id_inner(i).eq.phase_id_inner_expected(i), &
                                  "PHASE_ID_INNER_ for pair "//trim(to_string(i))//" is "// &
                                  trim(to_string(phase_id_inner(i)))//" expected "// &
                                  trim(to_string(phase_id_inner_expected(i))))
                  call assert_msg(789012345, phase_id_outer(i).eq.phase_id_outer_expected(i), &
                                  "PHASE_ID_OUTER_ for pair "//trim(to_string(i))//" is "// &
                                  trim(to_string(phase_id_outer(i)))//" expected "// &
                                  trim(to_string(phase_id_outer_expected(i))))
                  call assert_msg(861401638, aero_spec_inner(i).eq.aero_spec_inner_expected(i), &
                                  "AERO_SPEC_INNER_ for pair "//trim(to_string(i))//" is "// &
                                  trim(to_string(aero_spec_inner(i)))//" expected "// &
                                  trim(to_string(aero_spec_inner_expected(i))))
                  call assert_msg(091211379, aero_spec_outer(i).eq.aero_spec_outer_expected(i), &
                                  "AERO_SPEC_OUTER_ for pair "//trim(to_string(i))//" is "// &
                                  trim(to_string(aero_spec_outer(i)))//" expected "// &
                                  trim(to_string(aero_spec_outer_expected(i))))
                end do
              else if (scenario.eq.2) then
                call assert_msg(318992441, num_adjacent_pairs.eq.4, &
                                "Unexpected adjacent phase pair count: "//trim(to_string(num_adjacent_pairs)))
                allocate(diff_coeff_inner_expected(num_adjacent_pairs))
                allocate(diff_coeff_outer_expected(num_adjacent_pairs))
                diff_coeff_inner_expected = (/1.5d-9, 1.5d-10, 1.5d-9, 1.5d-10/)
                diff_coeff_outer_expected = (/1.5d-10, 1.5d-9, 1.5d-10, 1.5d-9/)
                phase_id_inner_expected = (/1,2,5,6/)
                phase_id_outer_expected = (/4,3,8,7/)
                aero_spec_inner_expected = (/1,4,9,12/)
                aero_spec_outer_expected = (/8,5,16,13/)
                do i = 1, num_adjacent_pairs
                  call assert_msg(198340125, almost_equal(diff_coeff_inner(i), diff_coeff_inner_expected(i), 1.0d-15), &
                                  "DIFF_COEFF_INNER_ for pair "//trim(to_string(i))//" is "// &
                                  trim(to_string(diff_coeff_inner(i)))//" expected "// &
                                  trim(to_string(diff_coeff_inner_expected(i))))
                  call assert_msg(479211506, almost_equal(diff_coeff_outer(i), diff_coeff_outer_expected(i), 1.0d-15), &
                                  "DIFF_COEFF_OUTER_ for pair "//trim(to_string(i))//" is "// &
                                  trim(to_string(diff_coeff_outer(i)))//" expected "// &
                                  trim(to_string(diff_coeff_outer_expected(i))))
                  call assert_msg(138784229, almost_equal(phase_id_inner(i), phase_id_inner_expected(i), 1.0d-15), &
                                  "PHASE_ID_INNER_ for pair "//trim(to_string(i))//" is "// &
                                  trim(to_string(phase_id_inner(i)))//" expected "// &
                                  trim(to_string(phase_id_inner_expected(i))))
                  call assert_msg(994300121, almost_equal(phase_id_outer(i), phase_id_outer_expected(i), 1.0d-15), &
                                  "PHASE_ID_OUTER_ for pair "//trim(to_string(i))//" is "// &
                                  trim(to_string(phase_id_outer(i)))//" expected "// &
                                  trim(to_string(phase_id_outer_expected(i))))
                  call assert_msg(204430899, almost_equal(aero_spec_inner(i), aero_spec_inner_expected(i), 1.0d-15), &
                                  "AERO_SPEC_INNER_ for pair "//trim(to_string(i))//" is "// &
                                  trim(to_string(aero_spec_inner(i)))//" expected "// &
                                  trim(to_string(aero_spec_inner_expected(i))))
                  call assert_msg(538824611, almost_equal(aero_spec_outer(i), aero_spec_outer_expected(i), 1.0d-15), &
                                  "AERO_SPEC_OUTER_ for pair "//trim(to_string(i))//" is "// &
                                  trim(to_string(aero_spec_outer(i)))//" expected "// &
                                  trim(to_string(aero_spec_outer_expected(i))))
                end do
              end if
              
          end select
        end do
      end if

      deallocate(camp_state)

#ifdef CAMP_USE_MPI
      ! convert the results to an integer
      if (run_condensed_phase_diffusion_test) then
        results = 0
      else
        results = 1
      end if
      rank_1_results = results
    end if

    ! Send the results back to the primary process
    call camp_mpi_transfer_integer(rank_1_results, results, 1, 0)

    ! convert the results back to a logical value
    if (camp_mpi_rank().eq.0) then
      if (results.eq.0) then
        run_condensed_phase_diffusion_test = .true.
      else
        run_condensed_phase_diffusion_test = .false.
      end if
    end if

    deallocate(buffer)
#endif

    ! Deallocate diffusion coefficient arrays if they were allocated
    if (allocated(diff_coeff_inner)) deallocate(diff_coeff_inner)
    if (allocated(diff_coeff_outer)) deallocate(diff_coeff_outer)
    if (allocated(phase_id_inner)) deallocate(phase_id_inner)
    if (allocated(phase_id_outer)) deallocate(phase_id_outer)
    if (allocated(aero_spec_inner)) deallocate(aero_spec_inner)
    if (allocated(aero_spec_outer)) deallocate(aero_spec_outer)
    if (allocated(diff_coeff_inner_expected)) deallocate(diff_coeff_inner_expected)
    if (allocated(diff_coeff_outer_expected)) deallocate(diff_coeff_outer_expected)
    if (allocated(phase_id_inner_expected)) deallocate(phase_id_inner_expected)
    if (allocated(phase_id_outer_expected)) deallocate(phase_id_outer_expected)
    if (allocated(aero_spec_inner_expected)) deallocate(aero_spec_inner_expected)
    if (allocated(aero_spec_outer_expected)) deallocate(aero_spec_outer_expected)

    deallocate(camp_core)

  end function run_condensed_phase_diffusion_test

!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!

end program camp_test_condensed_phase_diffusion
